# Load packages
import numpy as np
import pandas as pd

# Declare function
def AddIndexOfDissimilarityColumn(dataframe,
                                  group_a_count_column,
                                  group_b_count_column,
                                  list_of_grouping_variables=None,
                                  index_column_name='Index of Dissimilarity',
                                  add_contribution_column=True,
                                  contribution_column_name='Dissimilarity Contribution'):
    """
    Add a column containing the Index of Dissimilarity between two population groups.

    This function calculates the Index of Dissimilarity (D), the most widely used measure
    of residential segregation (or, more generally, of how unevenly two groups are spread
    across a set of geographic units). Each row of the DataFrame must represent a single
    geographic unit — such as a country, state, county, ZIP code, census tract, or block —
    and contain the count of each of the two groups living in that unit.

    The index is calculated as:

        D = 0.5 * sum( | a_i / A  -  b_i / B | )

    where a_i and b_i are the counts of group A and group B in unit i, and A and B are the
    total counts of each group across all units in the larger area. D ranges from 0 (both
    groups are distributed identically across units — perfect evenness) to 1 (the groups
    never share a unit — complete segregation).

    Because D describes a *collection* of units rather than any single unit, the same value
    is written to every row that belongs to the larger area. If list_of_grouping_variables
    is provided (e.g., a county or metro-area column on a tract-level dataset), D is
    calculated separately within each larger area, so each tract receives its own county's
    index. Otherwise, D is calculated across the entire DataFrame.

    Optionally, each unit's contribution to D — 0.5 * | a_i / A - b_i / B | — is also added.
    The contributions sum to D within each larger area, which makes it easy to see which
    units drive the overall level of segregation.

    The function is particularly useful for:
      * Measuring racial or ethnic residential segregation within cities or metro areas
      * Comparing segregation levels across counties, metros, or countries
      * Tracking changes in segregation over time (e.g., across census years)
      * Assessing how evenly two populations (e.g., income groups, age groups, language
        speakers) are distributed across a territory
      * Identifying which neighborhoods contribute most to an area's segregation

    Teaching Note
    -------------
    Comparing group shares one unit at a time ("this tract is 80% group A") tells you about
    individual places but not about the overall pattern. The Index of Dissimilarity
    summarizes the whole pattern with an intuitive interpretation: it is the share of either
    group that would have to move to a different unit for the two groups to be distributed
    identically. A D of 0.6 means 60% of group A (or group B) would need to relocate to
    achieve evenness. By convention, values below 0.3 are considered low, 0.3 to 0.6
    moderate, and above 0.6 high.

    D has important limitations analysts should keep in mind. It depends heavily on the
    geographic units chosen (the Modifiable Areal Unit Problem): smaller units such as
    blocks typically produce higher values than larger units such as tracts, so indices
    should only be compared when they are built from the same kind of unit. It is also
    "aspatial" — it ignores whether units with similar compositions are next to each other,
    so a checkerboard of segregated blocks and a city split cleanly in half can yield the
    same D. Finally, units with very small populations add random noise that biases D
    upward, so consider filtering or aggregating sparsely populated units first.

    Parameters
    ----------
    dataframe
        A pandas DataFrame where each row is a single geographic unit (e.g., a country,
        state, ZIP code, census tract, or block).
    group_a_count_column
        Name of the column containing the count of group A in each geographic unit.
        Values must be non-negative numbers.
    group_b_count_column
        Name of the column containing the count of group B in each geographic unit.
        Values must be non-negative numbers.
    list_of_grouping_variables
        Optional list of column names that define larger areas (e.g., ['County'] or
        ['State', 'Metro Area']) within which the index is calculated separately. If None,
        the index is calculated across the entire DataFrame. Defaults to None.
    index_column_name
        Name for the new column containing the Index of Dissimilarity. Defaults to
        'Index of Dissimilarity'.
    add_contribution_column
        If True, also adds a column containing each unit's contribution to the index.
        Defaults to True.
    contribution_column_name
        Name for the new contribution column. Only used if add_contribution_column=True.
        Defaults to 'Dissimilarity Contribution'.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame with the Index of Dissimilarity column (and,
        optionally, the contribution column) added. Units with a missing count are
        excluded from the calculation and receive a missing contribution. The index is
        missing for any larger area in which either group has a total count of zero.

    Examples
    --------
    # Measure segregation across the census tracts of a single city
    import pandas as pd
    tracts = pd.DataFrame({
        'Tract': ['001', '002', '003', '004'],
        'Group A Population': [900, 800, 100, 200],
        'Group B Population': [100, 200, 900, 800]
    })
    tracts = AddIndexOfDissimilarityColumn(
        tracts,
        group_a_count_column='Group A Population',
        group_b_count_column='Group B Population'
    )
    # Every row receives D = 0.7, meaning 70% of either group would need to move
    # for both groups to be evenly distributed across the four tracts

    # Compare segregation across counties using tract-level data
    tracts = pd.DataFrame({
        'County': ['Adams', 'Adams', 'Adams', 'Baker', 'Baker', 'Baker'],
        'Tract': ['001', '002', '003', '101', '102', '103'],
        'Group A Population': [500, 450, 50, 300, 320, 280],
        'Group B Population': [50, 100, 600, 310, 290, 300]
    })
    tracts = AddIndexOfDissimilarityColumn(
        tracts,
        group_a_count_column='Group A Population',
        group_b_count_column='Group B Population',
        list_of_grouping_variables=['County']
    )
    # Adams County receives a high index; Baker County receives an index near 0

    # Add only the index, with a custom column name
    states = pd.DataFrame({
        'State': ['A', 'B', 'C'],
        'Under 65': [5000, 7000, 3000],
        'Over 65': [1500, 1200, 1300]
    })
    states = AddIndexOfDissimilarityColumn(
        states,
        group_a_count_column='Under 65',
        group_b_count_column='Over 65',
        index_column_name='Age Dissimilarity',
        add_contribution_column=False
    )

    """

    # Check that the count columns exist
    for column_name in [group_a_count_column, group_b_count_column]:
        if column_name not in dataframe.columns:
            raise ValueError(f"Column '{column_name}' was not found in the dataframe.")

    # Check that the count columns are numeric and non-negative
    for column_name in [group_a_count_column, group_b_count_column]:
        if not pd.api.types.is_numeric_dtype(dataframe[column_name]):
            raise ValueError(f"Column '{column_name}' must contain numeric counts.")
        if (dataframe[column_name] < 0).any():
            raise ValueError(f"Column '{column_name}' contains negative values. Counts must be non-negative.")

    # Copy the dataframe so the original is not modified
    dataframe = dataframe.copy()

    # Warn about units with missing counts, which are excluded from the calculation
    missing_mask = dataframe[group_a_count_column].isna() | dataframe[group_b_count_column].isna()
    if missing_mask.any():
        print(f"Warning: {missing_mask.sum()} geographic unit(s) have a missing count and will be excluded from the calculation.")
    group_a_counts = dataframe[group_a_count_column].where(~missing_mask)
    group_b_counts = dataframe[group_b_count_column].where(~missing_mask)

    # Calculate the total of each group within each larger area (or across the whole dataframe)
    if list_of_grouping_variables is None:
        group_a_totals = pd.Series(group_a_counts.sum(), index=dataframe.index)
        group_b_totals = pd.Series(group_b_counts.sum(), index=dataframe.index)
    else:
        grouping_keys = [dataframe[column_name] for column_name in list_of_grouping_variables]
        group_a_totals = group_a_counts.groupby(grouping_keys, dropna=False).transform('sum')
        group_b_totals = group_b_counts.groupby(grouping_keys, dropna=False).transform('sum')

    # Calculate each unit's contribution to the index; areas where either group is absent are undefined
    group_a_totals = group_a_totals.replace(0, np.nan)
    group_b_totals = group_b_totals.replace(0, np.nan)
    contributions = 0.5 * (group_a_counts / group_a_totals - group_b_counts / group_b_totals).abs()

    # Sum the contributions to get the index for each larger area
    if list_of_grouping_variables is None:
        index_values = pd.Series(contributions.sum(min_count=1), index=dataframe.index)
    else:
        index_values = contributions.groupby(grouping_keys, dropna=False).transform(lambda x: x.sum(min_count=1))
    index_values = index_values.where(group_a_totals.notna() & group_b_totals.notna())

    # Add the new columns to the dataframe
    dataframe[index_column_name] = index_values
    if add_contribution_column:
        dataframe[contribution_column_name] = contributions

    # Return the updated dataframe
    return dataframe
