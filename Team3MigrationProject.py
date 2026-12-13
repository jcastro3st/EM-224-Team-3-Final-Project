"""
Final Project
Team 3

December 16, 2026
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from wordcloud import WordCloud

df = pd.read_csv("UN_Migrations.csv", header=None, low_memory=False)
print("Original Dataset:")
print(df.head())
print(df.shape)

columns = df.iloc[1, :241].tolist()                             #Column names from the second row
columns[0] = "Year"                                             #Assigning names to the first six columns
columns[1] = "Sort Order"
columns[2] = "Destination"
columns[3] = "Notes"
columns[4] = "Code"
columns[5] = "Data Type"

df = df.iloc[2:, :241].copy()                                   #Removing unnecessary rows and columns
df.columns = columns
df = df.replace(["..", "...", ""], pd.NA)

for col in df.columns[6:]:                                      #Convert data into numeric values
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

df["Code"] = pd.to_numeric(df["Code"], errors="coerce")         #Convert destination codes to numeric values
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")         #Convert year into numeric values

df = df.dropna(subset=["Year"])                                 #Remove rows without a year
df = df.reset_index(drop=True)

print("\nCleaned Dataset:")
print(df.head())

print("\nDataset Dimensions:")
print(df.shape)

print("\nAvailable Years:")
print(sorted(df["Year"].unique()))

print("\nDestinations:")                                        #Display all destination categories
print(df["Destination"].unique())

print("\nNumber of Records Per Year:")
print(df.groupby("Year")["Destination"].count())

print("\nDestination Examples:")
print(df[["Year", "Destination", "Code", "Data Type"]].head(20))

categories = [                                                  #Summary categories
    "WORLD",
    "More developed regions",
    "Less developed regions",
    "Least developed countries",
    "Less developed regions, excluding least developed countries"
]

summary = df[df["Destination"].isin(categories)]                #Total migration estimates for categories

print("\nMigration Summary:")
print(summary[["Year", "Destination", "Total"]].to_string(index=False))

categories = [                                                  #Major Migration categories
    "WORLD",
    "More developed regions",
    "Less developed regions",
    "Least developed countries",
    "High-income countries",
    "Middle-income countries",
    "Upper-middle-income countries",
    "Lower-middle-income countries",
    "Low-income countries"
]

cumulative_data = df[df["Destination"].isin(categories)]                    #Filter
cumulative_totals = cumulative_data.groupby("Destination")["Total"].sum()   #Cumulative totals across all years
print("\nCumulative Migration Totals (1990-2019):")
print(cumulative_totals.sort_values(ascending=False))

country_columns = df.columns[7:]                                    #Country columns
world_data = df[df["Destination"] == "WORLD"]
origin_totals = world_data[country_columns].sum()                   #Cumulative migration by origin

origin_totals = origin_totals.drop(                                 #Removes unnecessary categories
    labels=["Other North", "Other South"],
    errors="ignore"
)

top_origins = origin_totals.sort_values(                            #Top 15 origins
    ascending=False
).head(15)

print("\nTop 15 Countries of Origin (1990-2019):")
print(top_origins)

regions = [                                                         #Geographic regions
    "Africa",
    "Asia",
    "Europe",
    "Latin America and the Caribbean",
    "Northern America",
    "Oceania"
]

region_data = df[df["Destination"].isin(regions)]
region_totals = region_data.groupby("Destination")["Total"].sum()   #Cumulative migration

print("\nCumulative Migration by Geographic Region:")
print(region_totals.sort_values(ascending=False))


plt.figure(figsize=(12, 6))                                         #Graph, Cumulative Migrant Stock Estimates by Destination

region_totals.sort_values().plot(kind="barh")

plt.title("Cumulative Migrant Stock Estimates by Destination (1990-2019)")
plt.xlabel("Cumulative Migrant Population")
plt.ylabel("Geographic Region")
plt.tight_layout()
plt.show()



plt.figure(figsize=(12, 6))                                         #Graph, Top countries of origin

top_origins.sort_values().plot(kind="barh")

plt.title("Top 15 Countries of Origin (1990-2019)")
plt.xlabel("Cumulative Migrant Population")
plt.ylabel("Country of Origin")
plt.tight_layout()
plt.show()



country_destinations = df[                                          #Top 15 Destination Countries
    (df["Code"].notna()) &
    (df["Code"] < 900)
]

destination_totals = country_destinations.groupby(                  #Cumulative totals across all years
    "Destination"
)["Total"].sum().sort_values(ascending=False)

top_destinations = destination_totals.head(15)                      #Selection

print("\nTop 15 Destination Countries (1990-2019):")
print(top_destinations)

plt.figure(figsize=(12, 7))                                         #Graph, Top 15 destination countries

top_destinations.sort_values().plot(kind="barh")

plt.title("Top 15 Destination Countries (1990-2019)")
plt.xlabel("Cumulative Migrant Population")
plt.ylabel("Destination Country")
plt.tight_layout()
plt.show()



world_trend = df[df["Destination"] == "WORLD"].groupby(             #World migration over time
    "Year"
)["Total"].sum().sort_index()

plt.figure(figsize=(10, 6))                                         #Graph, Worldwide Migration

plt.plot(world_trend.index, world_trend.values, marker="o")

plt.title("Worldwide Migrant Stock (1990-2019)")
plt.xlabel("Year")
plt.ylabel("Migrant Stock")
plt.grid(True)
plt.tight_layout()
plt.show()



development_groups = [                                              #Developed and less developed regions
    "More developed regions",
    "Less developed regions"
]

development_data = df[
    df["Destination"].isin(development_groups)
]

development_trend = development_data.pivot_table(
    index="Year",
    columns="Destination",
    values="Total",
    aggfunc="sum"
)

plt.figure(figsize=(10, 6))                                         #Graph, Migrant Stock: More vs. Less Developed Regions

for group in development_groups:
    plt.plot(
        development_trend.index,
        development_trend[group],
        marker="o",
        label=group
    )

plt.title("Migrant Stock: More vs. Less Developed Regions")
plt.xlabel("Year")
plt.ylabel("Migrant Stock")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



latest_year = 2019                                                  #Geographic distribution in 2019

region_2019 = df[
    (df["Year"] == latest_year) &
    (df["Destination"].isin(regions))
]

region_2019_totals = region_2019.groupby(
    "Destination"
)["Total"].sum()

plt.figure(figsize=(10, 7))                                         #Graph, Distribution of Migrant Stock by Region (2019)

plt.pie(
    region_2019_totals,
    autopct="%1.1f%%",
    startangle=90
)

plt.legend(
    region_2019_totals.index,
    title="Geographic Regions",
    loc="center left",
    bbox_to_anchor=(1, 0.5)
)

plt.title("Migrant Stock Distribution by Region (2019)")
plt.tight_layout()
plt.show()



destination_cloud_data = country_destinations.groupby(              #Destination country distribution
    "Destination"
)["Total"].sum().sort_values(ascending=False).head(75)

wordcloud = WordCloud(
    width=1200,
    height=700,
    background_color="white",
    max_words=75,
    min_font_size=8,
    max_font_size=110,
    margin=2,
    prefer_horizontal=0.9,
    relative_scaling=0.4,
    collocations=False,
    random_state=42
).generate_from_frequencies(destination_cloud_data.to_dict())

plt.figure(figsize=(14, 8))                                         #Graph, Major Destination Countries (1990-2019) Wordcloud

plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")

plt.title("Major Destination Countries (1990-2019)")
plt.tight_layout()
plt.show()



latest_data = df[df["Year"] == 2019]

origin_columns = [
    col for col in df.columns[7:]
    if col not in ["Other North", "Other South"]
]

world_2019 = latest_data[                                           #Top 10 countries of origin
    latest_data["Destination"] == "WORLD"
]

origin_totals_2019 = world_2019[origin_columns].iloc[0]

top_10_origins = origin_totals_2019.sort_values(
    ascending=False
).head(10).index.tolist()

destination_data_2019 = latest_data[                                #Top 10 destination countries
    (latest_data["Code"].notna()) &
    (latest_data["Code"] < 900)
]

top_10_destinations = destination_data_2019.nlargest(
    10, "Total"
)["Destination"].tolist()

heatmap_data = destination_data_2019[
    destination_data_2019["Destination"].isin(top_10_destinations)
].set_index("Destination")[top_10_origins]

heatmap_data = heatmap_data.reindex(
    index=top_10_destinations,
    columns=top_10_origins
)

values = heatmap_data.to_numpy(dtype=float)

masked_values = np.ma.masked_where(
    ~np.isfinite(values) | (values <= 0),
    values
)

positive_values = values[np.isfinite(values) & (values > 0)]

plt.figure(figsize=(15, 10))                                    #Graph, Top Origin and Destination Countries (2019) Heatmap

cmap = plt.cm.viridis.copy()
cmap.set_bad("lightgray")

heatmap = plt.imshow(
    masked_values,
    aspect="auto",
    cmap=cmap,
    norm=LogNorm(
    vmin=positive_values.min(),
    vmax=positive_values.max()
    )
)

plt.colorbar(
    heatmap,
    label="Migrant Stock (Logarithmic Scale)"
)

plt.xticks(
    range(len(top_10_origins)),
    top_10_origins,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(top_10_destinations)),
    top_10_destinations
)

for i in range(len(top_10_destinations)):
    for j in range(len(top_10_origins)):
        value = values[i, j]

        if np.isfinite(value) and value > 0:
            plt.text(
                j, i,
                f"{value / 1_000_000:.1f}M",
                ha="center",
                va="center",
                color="white",
                fontsize=8
            )
        else:
            plt.text(
                j, i,
                "N/A",
                ha="center",
                va="center",
                color="black",
                fontsize=8
            )

plt.title("Top Origin and Destination Countries (2019)")
plt.xlabel("Country of Origin")
plt.ylabel("Destination Country")

plt.tight_layout()
plt.show()



income_groups = [
    "High-income countries",
    "Middle-income countries",
    "Low-income countries"
]

income_data = df[
    df["Destination"].isin(income_groups)
]

income_trend = income_data.pivot_table(
    index="Year",
    columns="Destination",
    values="Total",
    aggfunc="sum"
)

plt.figure(figsize=(11, 6))                                 #Graph, Migrant Stock Trends by Income Group (1990-2019)
for group in income_groups:
    plt.plot(
        income_trend.index,
        income_trend[group],
        marker="o",
        label=group
    )

plt.title("Migrant Stock Trends by Income Group (1990-2019)")
plt.xlabel("Year")
plt.ylabel("Migrant Stock")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



region_comparison = df[
    (df["Year"].isin([1990, 2019])) &
    (df["Destination"].isin(regions))
]

region_comparison = region_comparison.pivot_table(
    index="Destination",
    columns="Year",
    values="Total",
    aggfunc="sum"
)

region_comparison.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Migrant Stock by Region: 1990 vs. 2019")             #Graph, Migrant Stock by Region: 1990 vs. 2019
plt.xlabel("Geographic Region")
plt.ylabel("Migrant Stock")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Year")
plt.tight_layout()
plt.show()
