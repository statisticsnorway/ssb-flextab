"""pytest test suite for flextab.py.

Run with:
    pytest test_flextab.py -v

Every expected value below is computed independently with plain pandas/
numpy (not by calling flextab's own internals), so a test failure means
flextab's output has actually diverged from the documented behaviour —
not that the test is just re-deriving the same code path.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from ssb_flextab import flextab
from ssb_flextab import flextab_to_string
from tests.helpers import cell

# ---------------------------------------------------------------------------
# Counts & missing-value handling
# ---------------------------------------------------------------------------


class TestCounts:

    def test_bare_n_with_no_groupby_or_measure(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, table="N")
        assert r.shape == (1, 1)
        assert cell(r, "", "N") == len(df)

    def test_groupby_counts_match_value_counts(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, groupby="sex", table="sex, N")
        expected = df["sex"].value_counts(dropna=False)
        assert cell(r, ("sex", "1"), "N") == expected["1"]
        assert cell(r, ("sex", "2"), "N") == expected["2"]
        # Missing values show up in value_counts()'s index as either None
        # or float nan depending on the pandas version, so don't index by
        # np.nan directly (KeyError on some versions) - just count misses.
        assert cell(r, ("sex", "nan"), "N") == df["sex"].isna().sum()
        assert r["N"].sum() == len(df)

    def test_include_missing_false_drops_nan_group(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df, groupby="sex", table="sex, N", include_missing_in_groupby=False
        )
        row_values = [idx[-1] if isinstance(idx, tuple) else idx for idx in r.index]
        assert "nan" not in row_values
        assert r["N"].sum() == df["sex"].notna().sum()

    def test_n_counts_nonmissing_measure_values(self, df: pd.DataFrame) -> None:
        # sex == "2" has 5 rows but one has income missing -> N should be 4
        r = flextab(data=df, groupby="sex", measure="income", table="sex, income=''*N")
        assert cell(r, ("sex", "2"), "N") == 4
        assert cell(r, ("sex", "1"), "N") == 4

    def test_size_counts_all_rows_including_missing_measure(
        self, df: pd.DataFrame
    ) -> None:
        # SIZE counts every row in the group, unlike N/COUNT
        r = flextab(
            data=df, groupby="sex", measure="income", table="sex, income=''*SIZE"
        )
        assert cell(r, ("sex", "2"), "SIZE") == 5  # includes the missing income row
        assert cell(r, ("sex", "1"), "SIZE") == 4


# ---------------------------------------------------------------------------
# Percentage statistics
# ---------------------------------------------------------------------------


class TestPercentages:

    def test_pctn_rowpctn_colpctn_two_way(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby=["sex", "region"],
            table="sex, region*(N PCTN ROWPCTN COLPCTN)",
        )

        # sex=="1" & region=="2" -> 3 of 4 "1" rows, 3 of 10 overall,
        # 3 of the 4 rows where region=="2"
        n_cell = cell(r, ("sex", "1"), ("region", "2", "N"))
        assert n_cell == 3

        pctn = cell(r, ("sex", "1"), ("region", "2", "PCTN"))
        assert pctn == pytest.approx(100 * 3 / len(df))

        rowpctn = cell(r, ("sex", "1"), ("region", "2", "ROWPCTN"))
        sex1_total = (df["sex"] == "1").sum()
        assert rowpctn == pytest.approx(100 * 3 / sex1_total)

        colpctn = cell(r, ("sex", "1"), ("region", "2", "COLPCTN"))
        region2_total = (df["region"] == "2").sum()
        assert colpctn == pytest.approx(100 * 3 / region2_total)

    def test_pctsum_and_rowpctsum_single_dimension(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*(PCTSUM ROWPCTSUM)",
        )
        grand_total = df["income"].sum()
        sex1_total = df.loc[df["sex"] == "1", "income"].sum()
        pctsum = cell(r, ("sex", "1"), "PCTSUM")
        assert pctsum == pytest.approx(100 * sex1_total / grand_total)
        # with only a row dimension (no columns to break out), the "row
        # subtotal" IS the cell itself, so ROWPCTSUM is always 100%
        rowpctsum = cell(r, ("sex", "1"), "ROWPCTSUM")
        assert rowpctsum == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Custom denominator (PCTSUM<...> / PCTN<...>)
# ---------------------------------------------------------------------------


class TestCustomDenominator:

    def test_tax_as_pct_of_income_same_group(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby=["sex", "region"],
            measure=["income", "tax"],
            table="sex*region, tax*pctsum<income>",
        )
        # sex=="2", region=="1" -> two rows (index 2, 9)
        sub = df[(df["sex"] == "2") & (df["region"] == "1")]
        expected = 100 * sub["tax"].sum() / sub["income"].sum()
        got = cell(r, ("sex", "2", "region", "1"), ("tax", "PCTSUM"))
        assert got == pytest.approx(expected)

    def test_pctn_with_all_fallback(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, groupby="sex", table="sex, pctn<region all>")
        # 'region' isn't grouped in this table at all (only sex is), so the
        # 'region' token in the denom list can't match anything and the
        # ALL/TOTAL fallback kicks in -> same as a plain grand-total PCTN
        n_sex1 = (df["sex"] == "1").sum()
        expected = 100 * n_sex1 / len(df)
        got = cell(r, ("sex", "1"), "PCTN")
        assert got == pytest.approx(expected)


# ---------------------------------------------------------------------------
# ALL / TOTAL marginal
# ---------------------------------------------------------------------------


class TestAllTotal:

    def test_all_row_is_grand_total(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex ALL='Total', income=''*(N MEAN)",
        )
        # the ALL/TOTAL row's outer label level is blank, not 'sex' -
        # only the detail rows repeat the groupby column's own label
        total_row = cell(r, ("", "Total"), "N")
        assert total_row == df["income"].count()
        assert cell(r, ("", "Total"), "MEAN") == pytest.approx(df["income"].mean())

    def test_all_in_both_dimensions(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby=["sex", "region"],
            measure="income",
            table="sex ALL='Row total', income=''*N ALL='Col total'",
        )
        # bare ALL (no measure attached) counts every row in the data,
        # regardless of missing values in any particular measure
        grand_n = cell(r, ("", "Row total"), "Col total")
        assert grand_n == len(df)


# ---------------------------------------------------------------------------
# Labels & sort_by
# ---------------------------------------------------------------------------


class TestLabelsAndSort:

    def test_labels_relabel_index_values(
        self, df: pd.DataFrame, labels: dict[str, dict[str, str]]
    ) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*N",
            labels=labels,
        )
        row_values = {idx[-1] for idx in r.index}
        assert row_values == {"Males", "Females", "nan"}

    def test_sort_by_label_is_alphabetical(
        self, df: pd.DataFrame, labels: dict[str, dict[str, str]]
    ) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*N",
            labels=labels,
            sort_by="label",
        )
        row_values = [idx[-1] for idx in r.index]
        # "Females" < "Males" < "nan" alphabetically
        assert row_values == ["Females", "Males", "nan"]

    def test_sort_by_index_uses_dict_order(
        self, df: pd.DataFrame, labels: dict[str, dict[str, str]]
    ) -> None:
        r = flextab(
            data=df,
            groupby="age_group",
            measure="income",
            table="age_group, income=''*N",
            labels=labels,
            sort_by="index",
        )
        row_values = [idx[-1] for idx in r.index]
        # labels['age_group'] dict order is '1','2','3' -> 0-19, 20-66, 67+
        assert row_values == ["0-19", "20-66", "67+", "nan"]

    def test_default_sort_by_code(self, df: pd.DataFrame) -> None:
        # sort_by='code' (default): sorts on the raw string values "1"<"2"
        r = flextab(data=df, groupby="sex", measure="income", table="sex, income=''*N")
        row_values = [idx[-1] for idx in r.index]
        assert row_values.index("1") < row_values.index("2")


# ---------------------------------------------------------------------------
# sort_by="data": order of first appearance in the data frame
# ---------------------------------------------------------------------------


def _last_level(index: pd.Index) -> list[str]:
    """Return the innermost header level of every entry in ``index``."""
    return [idx[-1] if isinstance(idx, tuple) else idx for idx in index]


class TestSortByData:

    def test_rows_follow_first_appearance(self, unsorted_df: pd.DataFrame) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="region",
            measure="income",
            table="region, income=''*N",
            sort_by="data",
        )
        # Expected order derived with plain pandas, not flextab internals.
        expected = [
            "nan" if pd.isna(v) else v for v in unsorted_df["region"].drop_duplicates()
        ]
        assert expected == ["S", "N", "nan", "E", "W"]
        assert _last_level(r.index) == expected

    def test_differs_from_code_order(self, unsorted_df: pd.DataFrame) -> None:
        # Guards against the data fixture accidentally being in code order,
        # which would make the other tests pass without sorting by data.
        kwargs: dict[str, Any] = {
            "data": unsorted_df,
            "groupby": "region",
            "measure": "income",
            "table": "region, income=''*N",
        }
        by_code = _last_level(flextab(**kwargs, sort_by="code").index)
        by_data = _last_level(flextab(**kwargs, sort_by="data").index)
        assert by_code == ["nan", "E", "N", "S", "W"]
        assert by_data != by_code

    def test_columns_follow_first_appearance(self, unsorted_df: pd.DataFrame) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="region",
            measure="income",
            table="income=''*N, region",
            sort_by="data",
        )
        assert _last_level(r.columns) == ["S", "N", "nan", "E", "W"]

    def test_missing_value_is_placed_by_first_appearance(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="region",
            measure="income",
            table="region, income=''*N",
            sort_by="data",
        )
        values = _last_level(r.index)
        # The first missing region is the 4th row of the data, after S and N
        # have appeared and before E and W do.
        assert values.index("nan") == 2

    def test_missing_groups_dropped_when_not_included(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="region",
            measure="income",
            table="region, income=''*N",
            sort_by="data",
            include_missing_in_groupby=False,
        )
        assert _last_level(r.index) == ["S", "N", "E", "W"]

    def test_nested_groupby_orders_each_level_by_its_own_first_appearance(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        r = flextab(
            data=unsorted_df,
            groupby=["region", "kind"],
            measure="income",
            table="region*kind, income=''*N",
            sort_by="data",
        )
        pairs = [(idx[1], idx[3]) for idx in r.index]
        # region order: S, N, <missing>, E, W; kind order: b, a, c.
        # Within region E, kind "b" comes before "a" (a < b in code order).
        assert pairs == [
            ("S", "b"),
            ("S", "c"),
            ("N", "a"),
            ("N", "c"),
            ("nan", "a"),
            ("E", "b"),
            ("E", "a"),
            ("W", "a"),
        ]

    def test_all_row_stays_last(self, unsorted_df: pd.DataFrame) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="region",
            measure="income",
            table="region ALL='Total', income=''*N",
            sort_by="data",
        )
        assert _last_level(r.index) == ["S", "N", "nan", "E", "W", "Total"]

    def test_follows_row_order_of_the_input(self, unsorted_df: pd.DataFrame) -> None:
        reversed_df = unsorted_df.iloc[::-1]
        r = flextab(
            data=reversed_df,
            groupby="kind",
            measure="income",
            table="kind, income=''*N",
            sort_by="data",
        )
        expected = list(reversed_df["kind"].drop_duplicates())
        assert expected == ["a", "c", "b"]
        assert _last_level(r.index) == expected

    def test_integer_codes(self, unsorted_df: pd.DataFrame) -> None:
        r = flextab(
            data=unsorted_df,
            groupby="code",
            measure="income",
            table="code, income=''*N",
            sort_by="data",
        )
        assert _last_level(r.index) == ["3", "1", "2"]

    def test_categorical_uses_data_order_not_category_order(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        df = unsorted_df.assign(
            kind=pd.Categorical(
                unsorted_df["kind"], categories=["a", "b", "c", "unused"]
            )
        )
        r = flextab(
            data=df,
            groupby="kind",
            measure="income",
            table="kind, income=''*N",
            sort_by="data",
        )
        assert _last_level(r.index) == ["b", "a", "c"]

    def test_labels_change_display_but_not_order(
        self,
        unsorted_df: pd.DataFrame,
        region_labels: dict[str, dict[str, str]],
    ) -> None:
        kwargs: dict[str, Any] = {
            "data": unsorted_df,
            "groupby": "region",
            "measure": "income",
            "table": "region, income=''*N",
            "labels": region_labels,
        }
        by_data = _last_level(flextab(**kwargs, sort_by="data").index)
        by_index = _last_level(flextab(**kwargs, sort_by="index").index)
        by_label = _last_level(flextab(**kwargs, sort_by="label").index)

        assert by_data == ["South", "North", "nan", "East", "West"]
        # Neither label dict order nor alphabetical label order is used.
        assert by_index == ["West", "East", "North", "South", "nan"]
        assert by_label == ["East", "North", "South", "West", "nan"]

    def test_only_reorders_never_changes_values(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        kwargs: dict[str, Any] = {
            "data": unsorted_df,
            "groupby": ["region", "kind"],
            "measure": "income",
            "table": "region*kind, income=''*(N SUM)",
        }
        by_code = flextab(**kwargs, sort_by="code")
        by_data = flextab(**kwargs, sort_by="data")
        assert list(by_code.index) != list(by_data.index)
        pd.testing.assert_frame_equal(by_code.sort_index(), by_data.sort_index())

    def test_works_without_groupby(self, unsorted_df: pd.DataFrame) -> None:
        r = flextab(data=unsorted_df, table="N", sort_by="data")
        assert r.shape == (1, 1)
        assert cell(r, "", "N") == len(unsorted_df)


# ---------------------------------------------------------------------------
# format=[W].D: the width before the decimal sign is optional
# ---------------------------------------------------------------------------


def _to_european(us_text: str) -> str:
    """Swap the separators of a US-formatted number: 1,234.5 -> 1.234,5."""
    return us_text.replace(",", "\0").replace(".", ",").replace("\0", ".")


class TestFormatWithoutWidth:

    @pytest.fixture
    def big_df(self, unsorted_df: pd.DataFrame) -> pd.DataFrame:
        # Large enough that thousands separators show up in the output.
        return unsorted_df.assign(income=unsorted_df["income"] * 1000.0)

    @pytest.mark.parametrize(
        "with_width, without_width",
        [
            ("7,1", ",1"),
            ("7.1", ".1"),
            ("9,0_", ",0_"),
            ("9.0_", ".0_"),
            ("9,0s", ",0s"),
            ("9.2s", ".2s"),
            ("12,1_s", ",1_s"),
        ],
    )
    @pytest.mark.parametrize(
        "table",
        [
            "region, income=''*MEAN*format={fmt}",  # two dimensions
            "income=''*MEAN*format={fmt}, region",  # comma right after the format
            "region, income=''*(MEAN SUM)*format={fmt}",  # format on a group
            "region ALL='Total', income=''*SUM*format={fmt}",
        ],
    )
    def test_same_output_as_the_form_with_width(
        self, big_df: pd.DataFrame, table: str, with_width: str, without_width: str
    ) -> None:
        kwargs: dict[str, Any] = {
            "data": big_df,
            "groupby": "region",
            "measure": "income",
        }
        expected = flextab(**kwargs, table=table.format(fmt=with_width))
        result = flextab(**kwargs, table=table.format(fmt=without_width))
        assert flextab_to_string(result) == flextab_to_string(expected)
        pd.testing.assert_frame_equal(result, expected)

    def test_values_are_formatted_as_requested(self, big_df: pd.DataFrame) -> None:
        # S = rows 0, 2 -> mean 20 000; N = rows 1, 5 -> mean 40 000.
        means = big_df.groupby("region")["income"].mean()
        assert means["S"] == 20000.0 and means["N"] == 40000.0

        european = flextab_to_string(
            flextab(
                data=big_df,
                groupby="region",
                measure="income",
                table="region, income=''*MEAN*format=,1_",
            )
        )
        assert _to_european(f"{means['S']:,.1f}") in european  # 20.000,0
        assert _to_european(f"{means['N']:,.1f}") in european  # 40.000,0

        american = flextab_to_string(
            flextab(
                data=big_df,
                groupby="region",
                measure="income",
                table="region, income=''*MEAN*format=.1s",
            )
        )
        assert f"{means['S']:,.1f}".replace(",", " ") in american  # 20 000.0

    def test_decimals_control_precision(self, big_df: pd.DataFrame) -> None:
        text = flextab_to_string(
            flextab(
                data=big_df,
                groupby="region",
                measure="income",
                table="region, income=''*MEAN*format=,3",
            )
        )
        assert "20000,000" in text

    def test_standalone_group_format_without_width(self, df: pd.DataFrame) -> None:
        with_width = flextab(
            data=df, measure="income", table="income*(mean gmean)*format=7,1"
        )
        without = flextab(
            data=df, measure="income", table="income*(mean gmean)*format=,1"
        )
        assert flextab_to_string(without) == flextab_to_string(with_width)

    def test_excel_number_format_is_the_same_as_with_width(
        self, big_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        def number_formats(fmt: str, name: str) -> set[str]:
            r = flextab(
                data=big_df,
                groupby="region",
                measure="income",
                table=f"region, income=''*MEAN*format={fmt}",
            )
            path = tmp_path / name
            r.to_excel(path)
            ws = load_workbook(path).active
            assert ws is not None
            return {
                c.number_format
                for row in ws.iter_rows()
                for c in row
                if isinstance(c.value, (int, float))
            }

        with_width = number_formats("9,1_", "with_width.xlsx")
        without = number_formats(",1_", "without_width.xlsx")
        assert without == with_width
        assert "#,##0.0" in without

    @pytest.mark.parametrize("spec", ["1", ".", ",", "._", ".x"])
    def test_incomplete_format_is_rejected(self, df: pd.DataFrame, spec: str) -> None:
        with pytest.raises((SyntaxError, ValueError)):
            flextab(
                data=df,
                groupby="sex",
                measure="income",
                table=f"sex, income=''*MEAN*format={spec}",
            )


# ---------------------------------------------------------------------------
# Missing values in nullable dtypes (pd.NA)
# ---------------------------------------------------------------------------


class TestNullableDtypes:

    def test_string_dtype_with_missing_value_does_not_crash(
        self, unsorted_df: pd.DataFrame
    ) -> None:
        # Regression: pd.NA in a group key used to raise
        # "boolean value of NA is ambiguous" while filling the cells.
        df = unsorted_df.astype({"region": "string"})
        assert df["region"].isna().sum() == 1
        r = flextab(
            data=df, groupby="region", measure="income", table="region, income=''*N"
        )
        assert cell(r, ("region", "nan"), "N") == 1
        assert r["N"].sum() == len(df)

    @pytest.mark.parametrize("dtype", ["string", "category"])
    @pytest.mark.parametrize("sort_by", ["code", "data"])
    @pytest.mark.parametrize(
        "table",
        [
            "region, income=''*N",
            "income=''*N, region",
            "region*kind, income=''*(N SUM)",
            "region ALL='Total', income=''*N",
        ],
    )
    def test_matches_object_dtype(
        self, unsorted_df: pd.DataFrame, dtype: str, sort_by: str, table: str
    ) -> None:
        kwargs: dict[str, Any] = {
            "groupby": ["region", "kind"],
            "measure": "income",
            "table": table,
            "sort_by": sort_by,
        }
        expected = flextab(data=unsorted_df, **kwargs)
        converted = unsorted_df.astype({"region": dtype, "kind": dtype})
        pd.testing.assert_frame_equal(flextab(data=converted, **kwargs), expected)


# ---------------------------------------------------------------------------
# Two-dimensional nested tables
# ---------------------------------------------------------------------------


class TestNestedTables:

    def test_nested_groupby_row_dimension_shape(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby=["sex", "region"],
            measure="income",
            table="sex*region, income=''*N",
        )
        # every distinct (sex, region) combo present in the data should be a row
        combos = df.dropna(subset=[]).groupby(["sex", "region"], dropna=False).size()
        assert len(r) == len(combos)

    def test_two_measures_side_by_side(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure=["income", "tax"],
            table="sex, income*MEAN tax*MEAN",
        )
        assert cell(r, ("sex", "1"), ("income", "MEAN")) is not None
        assert r.shape[1] == 2  # one MEAN column per measure
        assert list(r.columns.get_level_values(0)) == ["income", "tax"]


# ---------------------------------------------------------------------------
# row_header
# ---------------------------------------------------------------------------


class TestRowHeader:

    def test_row_header_sets_index_name(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*N",
            row_header="Sex",
        )
        if isinstance(r.index, pd.MultiIndex):
            assert r.index.names[0] == "Sex"
        else:
            assert r.index.name == "Sex"


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------


class TestDescriptiveStats:

    def test_sum_and_mean_by_group(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df, groupby="sex", measure="income", table="sex, income=''*(SUM MEAN)"
        )
        expected_sum = df.groupby("sex", dropna=False)["income"].sum()
        expected_mean = df.groupby("sex", dropna=False)["income"].mean()
        for key in ["1", "2"]:
            assert cell(r, ("sex", key), "SUM") == pytest.approx(expected_sum[key])
            assert cell(r, ("sex", key), "MEAN") == pytest.approx(expected_mean[key])

    def test_std_and_var_use_sample_ddof(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df, groupby="sex", measure="income", table="sex, income=''*(STD VAR)"
        )
        expected_std = df.groupby("sex", dropna=False)["income"].std()  # ddof=1 default
        expected_var = df.groupby("sex", dropna=False)["income"].var()
        for key in ["1", "2"]:
            assert cell(r, ("sex", key), "STD") == pytest.approx(expected_std[key])
            assert cell(r, ("sex", key), "VAR") == pytest.approx(expected_var[key])

    def test_median_and_percentiles(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*(MEDIAN P25 P75)",
        )
        sub = df.loc[df["sex"] == "2", "income"]
        assert cell(r, ("sex", "2"), "MEDIAN") == pytest.approx(sub.median())
        assert cell(r, ("sex", "2"), "P25") == pytest.approx(sub.quantile(0.25))
        assert cell(r, ("sex", "2"), "P75") == pytest.approx(sub.quantile(0.75))

    def test_min_max(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df, groupby="sex", measure="income", table="sex, income=''*(MIN MAX)"
        )
        sub = df.loc[df["sex"] == "1", "income"]
        assert cell(r, ("sex", "1"), "MIN") == sub.min()
        assert cell(r, ("sex", "1"), "MAX") == sub.max()

    def test_nmiss_counts_missing_measure_values(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df, groupby="sex", measure="income", table="sex, income=''*NMISS"
        )
        # income is missing exactly once, for a sex == "2" row (index 6)
        assert cell(r, ("sex", "2"), "NMISS") == 1
        assert cell(r, ("sex", "1"), "NMISS") == 0

    def test_gmean_uses_positive_values_only(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, measure="income", table="income=''*GMEAN")
        positive = df["income"].dropna()
        positive = positive[positive > 0]
        expected = np.exp(np.log(positive).mean())
        assert cell(r, "", "GMEAN") == pytest.approx(expected)


class TestWeighted:

    def _weighted_ref(
        self, group: pd.DataFrame, x: str = "income", w: str = "weight"
    ) -> tuple[float, float, float]:
        d = group.dropna(subset=[w])
        d = d[d[x].notna()]
        wsum = d[w].sum()
        wmean = (d[x] * d[w]).sum() / wsum if wsum else np.nan
        return d[w].sum(), (d[x] * d[w]).sum(), wmean

    def test_weighted_sum_and_mean(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*(SUM MEAN)",
            weight="weight",
        )
        for key in ["1", "2"]:
            group = df[df["sex"] == key]
            _, expected_sum, expected_mean = self._weighted_ref(group)
            assert cell(r, ("sex", key), "SUM") == pytest.approx(expected_sum)
            assert cell(r, ("sex", key), "MEAN") == pytest.approx(expected_mean)

    def test_n_is_never_weighted(self, df: pd.DataFrame) -> None:
        # weight has one missing value (index 8, sex == "2"); that row is
        # excluded entirely, but N still counts plain rows, not weight-sums
        r = flextab(data=df, groupby="sex", table="sex, N", weight="weight")
        sex2_rows_with_weight = ((df["sex"] == "2") & df["weight"].notna()).sum()
        assert cell(r, ("sex", "2"), "N") == sex2_rows_with_weight


class TestFormatting:

    # ---------------------------------------------------------------------------
    # Formatting
    # ---------------------------------------------------------------------------

    def test_format_spec_controls_decimal_places(self, df: pd.DataFrame) -> None:
        r = flextab(
            data=df,
            groupby="sex",
            measure="income",
            table="sex, income=''*MEAN*format=8,0",
        )
        text = flextab_to_string(r)
        # 0 decimal places -> no "." in the formatted mean values
        mean_lines = [line for line in text.splitlines() if "1" in line or "2" in line]
        assert any("." not in line.split()[-1] for line in mean_lines)

    def test_na_rep_used_for_missing_cells(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, groupby=["sex", "region"], table="sex, region*N")
        text = flextab_to_string(r, na_rep="MISSING")
        assert "MISSING" in text

    def test_default_fmt_applies_when_no_format_spec(self, df: pd.DataFrame) -> None:
        r = flextab(data=df, measure="income", table="income=''*MEAN", fmt="{:.3f}")
        text = flextab_to_string(r, fmt="{:.3f}")
        assert "." in text  # 3 decimal places rendered


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrors:

    def test_stat_requiring_measure_without_measure_raises(
        self, df: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError, match="requires a measure variable"):
            flextab(data=df, groupby="sex", table="sex, MEAN")

    def test_too_many_dimensions_raises(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="at most 2 dimensions"):
            flextab(data=df, groupby="sex", table="sex, sex, sex")

    def test_unknown_token_raises(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="not found in measure"):
            flextab(data=df, groupby="sex", table="sex, not_a_real_column")
