# %% [markdown]
# # Flextab Tutorial
# Below are some examples on how to use `flextab` for creating different
# kind of statistical tables.

# %%
from pprint import pprint

import pandas as pd

from ssb_flextab import flextab

# %% [markdown]
# ## Data set for tutorial

# %%
df = pd.DataFrame(
    {
        "sex": ["1", "1", "2", "1", None, "2", "2", "1", "2", "2"],
        "age_group": ["2", "1", "2", "3", "1", "2", "2", "2", "3", None],
        "region": [None, "2", "1", "2", "2", "3", "3", "2", "2", "1"],
        "education": ["3", "2", "3", "1", "3", "3", "3", "1", "3", "2"],
        "income": [300, 100, 450, 200, 650, 750, None, 850, 400, 350],
        "tax": [100, 10, 200, 90, 340, 370, 30, None, 150, 150],
        "weight": [1.5, 3.2, 1.7, 2.2, 6.1, 4.2, 1.9, 4.8, None, 8.2],
    }
)

labels = {
    "sex": {"1": "Males", "2": "Females"},
    "age_group": {"1": "0-19", "2": "20-66", "3": "67+"},
    "region": {"1": "West", "2": "East", "3": "Central"},
    "education": {
        "3": "Higher education",
        "2": "Secondary school",
        "1": "Elementary school",
    },
}
pprint(df)
pprint(labels)

# %% [markdown]
# ## Just groupby
# With just defining a groupby column it will count the number of observations (N)

# %%
flextab(data=df, groupby="region")

# %% [markdown]
# ## Just measure
# With just a measure column it will count the number of observations (N) and mean of the measure column

# %%
flextab(data=df, measure="income")

# %% [markdown]
# ## Both measure and groupby
# When we add a measure column it will count the number of observations with values and the mean for the measure column and group it by the groupby column

# %%
flextab(data=df, measure="income", groupby="region")

# %% [markdown]
# When we add a groupby column they must be put within a list. It will make a stacked table first grouped by the first groupby column and then by second, and count the number of observations and average for the measure column.

# %%
flextab(data=df, measure="income", groupby=["region", "sex"])

# %% [markdown]
# ## The table parameter
# So far the tables are made as default tables. Now, let us introduce the table parameter. With it we define the table content and layout ourselves in a very flexible way. The table parameter must be put within quotes. When column names are used in the table parameter they shall **not** be within qoutes. Beware that when we use qoutes within the table parameter it should use another quote (like double quotes for the parameter and single quotes within the parameter).
#
# We start with a simple table in one dimension where make a distribution of the regions. The default count for groupby columns is the number of observations (n)

# %%
flextab(
    data=df,
    groupby="region",
    table="""
    region
    """,
)

# %% [markdown]
# Next, we use a measure column instead. For measure columns we have several different statistics to choose from. Here is an example.

# %%
flextab(
    data=df,
    measure="income",
    table="""
    income * (n nmiss sum mean)
    """,
)

# %% [markdown]
# We can combine groupby and measure columns in our table.

# %%
flextab(
    data=df,
    groupby="region",
    measure="income",
    table="""
    income * region * (n nmiss sum mean)
    """,
)

# %% [markdown]
# ## Two dimensions
# We can define two dimensions in the table parameter, rows and columns, and they are separated by a comma. Here is a table where we put *region* in the rows and *sex* in the columns. The default count is the number of observations (N).

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    table="""
    region
    ,
    sex
    """,
)

# %% [markdown]
# ## Nested groupby in the rows
# We can add a groupby column and nest it in to the region in the rows with an asterisk (*). For each value of region there will be a distribution of education

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education"],
    table="""
    region * education
    ,
    sex
    """,
)

# %% [markdown]
# ## Nested groupby in the rows and columns
# We can add another groupby column and nest it in to the sex in the rows with an asterisk (*) as well

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education", "age_group"],
    table="""
    region * education
    ,
    sex * age_group
    """,
)

# %% [markdown]
# ## Stacked groupby in the rows and columns
# Instead of nesting columns we can stack them, we just remove the asterisk

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education", "age_group"],
    table="""
    region education
    ,
    sex age_group
    """,
)

# %% [markdown]
# ## Totals
# Now we introduce the `total`keyword for adding totals to our table.
# We can also combine nesting and stacking. In the next example there will be stacked *sex* and *education* for each region

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education"],
    table="""
    total region * (sex education)
    ,
    n
    """,
)

# %% [markdown]
# ## Totals and sub-totals
# Now we can change to nested column in the rows, with totals. When `total` is nested to a group column, there will be made sub-totals.

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education"],
    table="""
    total region * (total education)
    ,
    total sex
    """,
)

# %% [markdown]
# ## Totals grouped
# By adding parenthesis around the `total` and *region* we cross the total with education as well. This means there will be distribution of education for the total as well as for each region.

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education"],
    table="""
    (total region) * (total education)
    ,
    total sex
    """,
)

# %% [markdown]
# ## Independent totals
# Now, let us introduce a measure column again and some calculations. The `total` in the columns is not connected to the income and calcualtions, hence only the number of observations will be counted for the total.

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    total sex * income * (n sum mean)
    """,
)

# %% [markdown]
# ## Totals connected to measure column
# When we put parenthesis around `total` and *region*, and connect it to *income* and calculations, we get all the statistics for the total as well.

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    (total sex) * income * (n sum mean)
    """,
)

# %% [markdown]
# ## Different statistical calculations
# Some of the calculations we can do on the measure columns is used below.

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    income * (n nmiss size sum median mean gmean hmean min max std stderr var p1 p99 qrange)
    """,
)

# %% [markdown]
# We can swap the rows and columns

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    income * (n nmiss size sum median mean gmean hmean min max std stderr var p1 p99 qrange)
    ,
    total region
    """,
)

# %% [markdown]
# ## Weighted tables
# We can calculate weighted figures by adding the `weight` parameter. Beware that rows with missing values for the weight column will be excluded from all the calculations.
#
# **NB!** The std, stderr and var is different from the Sas results

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    weight="weight",
    table="""
    income * (n nmiss size sum median mean gmean hmean min max std stderr var p1 p25 p75 p99 qrange)
    ,
    total region
    """,
)

# %% [markdown]
# ## Percentages
# We can calculate percentages of the number of observations or the sum of a measure column
# - pctn
# - pctsum
#
# There are 3 basic percentages:
# - Total
# - Row
# - Column
#
# These two can be combined to:
# - rowpctn
# - rowpctsum
# - colpctn
# - colpctsum

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    (pctn income*pctsum) * (total sex)
    """,
)

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    (rowpctn income * rowpctsum) * (total sex)
    """,
)

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    (colpctn income * colpctsum) * (total sex)
    """,
)

# %% [markdown]
# ## Percentage of count and sum
# Beware that the percentage of the count (PCTN), will be different when we combine it
# with a measure column and that column have missing values.
# That is because the missing values are omitted for the count of measure column occurence.
# We see an example below where there is a missing income for the combination sex equals 2
# and region equals 3.

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    table="""
    total region
    ,
    (colpctn colpctsum) * income * (total sex)
    """,
)

# %%
flextab(
    data=df,
    groupby=["region", "sex"],
    measure="income",
    weight="weight",
    table="""
    total region
    ,
    (colpctn income * colpctsum) * (total sex)
    """,
)

# %% [markdown]
# ## Specify percentage denominator
# Besides the default percentages we can decide the denominator ourselves by putting it within angle brackets. Here we want the regions two add up to 100 percent for the total and each value of sex.

# %%
flextab(
    data=df,
    groupby=["region", "sex", "education"],
    table="""
    (total sex) * (total region)
    ,
    (total education)*pctn<region>
    """,
)

# %% [markdown]
# We can use a measure column as the denominator to another measure column, which will be the numerator.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    (total region)
    ,
    sum * (income tax) pctsum<income> * tax
    """,
)

# %% [markdown]
# ## Format numbers in the table cells
# We can format the numbers in the table cells by adding formats within the table parameter. First American with thousands separator.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    (total region)
    ,
    sum * (income tax) * format=9.0_ pctsum<income> * tax * format=9.1
    """,
)

# %% [markdown]
# Then European with thousands separator.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    (total region)
    ,
    sum * (income tax) * format=9,0s pctsum<income> * tax * format=9,1
    """,
)

# %% [markdown]
# The number before the decimal sign is the SAS-style total width. It is ignored, so it can be left out. This gives the same table as above.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    (total region)
    ,
    sum * (income tax) * format=,0s pctsum<income> * tax * format=,1
    """,
)

# %% [markdown]
# ## Row and column label texts
# We can change or omit label texts.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    total region=''
    ,
    sum='' * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
    row_header="Region",
)

# %% [markdown]
# ## Exclude missing values for groupby columns
# We can exclude missing values in groupby columns. The whole row with the missing values for the column with the missing value will be excluded.

# %%
flextab(
    data=df,
    groupby="region",
    measure=["income", "tax"],
    table="""
    (total region='')
    ,
    sum='' * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
    row_header="Region",
    include_missing_in_groupby=False,
)

# %% [markdown]
# ## Replace codes with texts
# We use the `labels` parameter to replace the codes with texts. These labels must exist in a nested dictionary. The default is to sort by the code.

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    measure="income",
    table="""
    (total education='')
    ,
    (total region='') * income='' * rowpctsum='' * format=9,1
    """,
    row_header="Education",
    labels=labels,
    sort_by="code",
)

# %% [markdown]
# ## Sort the groupby columns
# We use the `sort_by` parameter to change the sorting order.

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    table="""
    (total education='')
    ,
    (total region='')
    """,
    labels=labels,
    sort_by="code",
)

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    measure="income",
    table="""
    (total education='')
    ,
    (total region='') * income='' * rowpctsum='' * format=9,1
    """,
    row_header="Education",
    labels=labels,
    sort_by="label",
)

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    measure="income",
    table="""
    (total education='')
    ,
    (total region='') * income='' * rowpctsum='' * format=9,1
    """,
    row_header="Education",
    labels=labels,
    sort_by="index",
)

# %% [markdown]
# With `sort_by="data"` the values are sorted by their first appearance in the data frame.

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    measure="income",
    table="""
    (total education='')
    ,
    (total region='') * income='' * rowpctsum='' * format=9,1
    """,
    row_header="Education",
    labels=labels,
    sort_by="data",
)

# %% [markdown]
# ## Specify character for empty cells
# We can change the dot in the cells without values to another character

# %%
flextab(
    data=df,
    groupby=["education", "region"],
    measure="income",
    table="""
    (total education='')
    ,
    (total region='') * income='' * rowpctsum='' * format=9,1
    """,
    row_header="Education",
    labels=labels,
    sort_by="index",
    na_rep="-",
)

# %% [markdown]
# ## Styling colours
# There are also some styling options to add some colours to the table. These must be defined in dictionary which on ore more of these keys:
# - **header_bg**   background colour for the column header rows
# - **header_fg**   foreground (text) colour for column header rows
# - **row_header_bg**    background colour for the row index cells
# - **row_header_fg**    foreground colour for the row index cells
# - **row_bg**      background colour for data cells
# - **row_fg**      foreground colour for data cells
# - **cell_bg**  alternating row background colours — either a single
#                 colour (applied to every other row) or a 2-tuple
#                 (colour0, colour1) that cycles through all rows:
#                 row 0 → colour0, row 1 → colour1, row 2 → colour0, …
# - **cell_fg**  same as cell_bg but for foreground (text) colour
#
# The colours may be specified in any of these ways:
# - **named colour** Most common colours can be specified by name, header_bg='pink'
# - **Hexadecimal colors** Colours represented by hexadecimal figures, cell_bg=('#ecfeed', '#ffffff')
# - **RGB tuples** Colours represented as Red, Green, Blue in a tuple, row_bg=(110, 230, 30)

# %%
tabstyle = {
    "header_bg": "#ecfeed",
    "row_header_bg": "#ecfeed",
    #    'row_bg': '#ecfeed',
    "row_bg": (110, 230, 30),
    "cell_bg": ("#ecfeed", "#ffffff"),
}

flextab(
    data=df,
    groupby="education",
    measure=["income", "tax"],
    table="""
    (total education='')
    ,
    sum * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
    row_header="Education",
    include_missing_in_groupby=False,
    labels=labels,
    sort_by="index",
    style=tabstyle,
)

# %% [markdown]
# ## Export table to Excel or Markdown
# We can export the table to different formats, like Excel or markdown.
#
# Beware that output tables may contain sensitive data. Don't save output tables
# to a github repository. In the examples below they are stored in the working directory.
# Change the directory to a placement outside the repository before you export tables to external files.
#
# Here is an example on export to Excel.

# %%
tab = flextab(
    data=df,
    groupby="education",
    measure=["income", "tax"],
    table="""
    (total education='')
    ,
    sum * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
    row_header="Education",
    include_missing_in_groupby=False,
    labels=labels,
    sort_by="index",
    style=tabstyle,
)

excel_filename = "tab1.xlsx"

tab.to_excel(excel_filename)

# %% [markdown]
# We can export the table to a markdown file. However, the layout will not be as nice as for the output in the browser.

# %%
tab = flextab(
    data=df,
    groupby=["education", "sex"],
    measure=["income", "tax"],
    table="""
    (total education='') * (total sex='')
    ,
    sum * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
    row_header="Education",
    include_missing_in_groupby=False,
    labels=labels,
    sort_by="index",
    style=tabstyle,
)

tab_md = tab.to_markdown()

markdown_filename = "tab1.md"
with open(markdown_filename, "w", encoding="utf-8") as f:
    f.write(tab_md)

# %% [markdown]
# When we use `_repr_html`, the table will be rendered as html and the layout will be kept.

# %%
markdown_filename = "tab1b.md"
with open(markdown_filename, "w", encoding="utf-8") as f:
    f.write(tab._repr_html_())

# %% [markdown]
# ## Several tables made in a loop
# Loop to make table for each unique value for a column, but first a table for the total

# %%
sex_list = ["Total", *df["sex"].unique().tolist()]

for s, r in zip(sex_list, range(0, len(sex_list)), strict=True):
    if r == 0:
        rows = df
        print("\nTable 1: Education and region. Total")
    else:
        if pd.isna(s):
            rows = df[df["sex"].isna()]
        else:
            rows = df[df["sex"] == s]
        labs = labels["sex"].get(s, "Unknown sex")
        print(f"\nTable 1.{r}: Education and region. {labs}.")
    print(
        flextab(
            data=rows,
            groupby=["education", "region"],
            measure=["income", "tax"],
            table="""
    (total education='') * (total region='')
    ,
    sum * (income='Income' tax='Tax') * format=9,0s pctsum=''<income> * tax='Tax %' * format=9,1
    """,
            labels=labels,
            sort_by="index",
        )
    )
