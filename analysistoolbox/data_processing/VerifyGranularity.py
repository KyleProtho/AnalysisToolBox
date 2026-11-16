# Load packages
import pandas as pd
from IPython.display import display, Markdown

# Declare function
def VerifyGranularity(dataframe,
                      list_of_key_columns,
                      set_key_as_index=True,
                      print_as_markdown=True):
    """
    Verify and enforce a unique level of granularity for a DataFrame.

    This function validates whether a specified combination of columns uniquely
    identifies each row in the DataFrame. It creates a composite 'Dataset Key' by
    concatenating the specified columns and compares the total row count against
    the number of unique keys. This is a critical step in data validation to ensure
    integrity before joining datasets or performing aggregations.

    The function is particularly useful for:
      * Validating primary key assumptions in new datasets
      * Ensuring data integrity before performing table joins
      * Identifying unexpected duplicates in transactional logs
      * Documenting the grain/level of analysis for a dataset
      * Preparing DataFrames for indexing in specialized time-series or panel data
      * Debugging ETL pipelines where row duplication may have occurred

    Teaching Note
    -------------
    Granularity (or "grain") is the answer to the question "what does one row
    represent?" — one customer, one order, one customer per day, and so on. Almost
    every downstream calculation silently assumes a grain. If you believe a table is
    one row per customer but some customers appear twice, sums double-count, averages
    are weighted toward the duplicates, and joins "fan out," multiplying rows in the
    result without raising any error. Because these mistakes produce plausible-looking
    numbers, they are among the most common and hardest-to-spot errors in analysis.
    Verifying the grain up front turns an implicit assumption into a tested fact, and
    inspecting the most duplicated keys usually reveals why the assumption failed: a
    missing key column (e.g., a date or version field), true duplicate records, or a
    prior join that multiplied rows.

    The function provides visual feedback (check marks or warnings) and can
    optionally transform the composite key into the DataFrame's primary index.
    When the key columns do not uniquely identify each row, it also shows the
    5 key combinations with the highest record counts, followed by the original
    records for the most duplicated combination(s) (all ties are included).

    Parameters
    ----------
    dataframe
        The pandas DataFrame to investigate.
    list_of_key_columns
        A list of column names that are expected to form a unique identifier for
        each row. Columns will be concatenated with a ' -- ' separator.
    set_key_as_index
        If True, the calculated composite key will be set as the DataFrame's
        index, and the temporary 'Dataset Key' column will be removed.
        Defaults to True.
    print_as_markdown
        If True, results and warnings are formatted using IPython Markdown for
        rich display in Jupyter Notebooks. If False, standard print statements
        are used. Defaults to True.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame. If `set_key_as_index` is True, the
        composite key is set as its index; otherwise the original index is kept.
        The input DataFrame is never modified.

    Examples
    --------
    # Verify granularity of sales data by Date and StoreID
    import pandas as pd
    sales = pd.DataFrame({
        'Date': ['2023-01-01', '2023-01-01', '2023-01-02'],
        'StoreID': [101, 102, 101],
        'Revenue': [5000, 6200, 4800]
    })
    sales_indexed = VerifyGranularity(
        sales, 
        ['Date', 'StoreID'], 
        set_key_as_index=True
    )
    # Prints success message and sets index to '2023-01-01 -- 101', etc.

    # Detect duplicates in customer records
    customers = pd.DataFrame({
        'Email': ['test@abc.com', 'test@abc.com', 'user2@abc.com'],
        'Name': ['John', 'John Doe', 'Jane']
    })
    VerifyGranularity(customers, ['Email'], print_as_markdown=False)
    # Prints a warning: counts will not match due to the duplicate Email.
    # Also prints the duplicate counts by Email and the two 'test@abc.com' records.

    """
    
    # Work on a copy so the caller's DataFrame is not modified
    dataframe = dataframe.copy()

    # Create key column from list of key columns
    first_col = list_of_key_columns[0]
    dataframe['Dataset Key'] = dataframe[first_col].astype(str)
    
    # If more than 1 column listed, concatenate columns together
    if len(list_of_key_columns) > 1:
        for key_col in list_of_key_columns[1:]:
            dataframe['Dataset Key'] = dataframe['Dataset Key'].astype(str) + " -- " + dataframe[key_col].astype(str)
    
    # Get row count and distinct key count
    row_count = len(dataframe.index)
    distinct_key_count = len(pd.unique(dataframe['Dataset Key']))
    
    # Create row count string, format the count with thousands separator, and print it
    row_count_string = "Number of rows in dataframe: " + "{:,}".format(row_count)
    # Create distinct key count string, format the count with thousands separator, and print it
    distinct_key_count_string = "Distinct count of Dataset Keys: " + "{:,}".format(distinct_key_count)
    
    # Show granularity results as markdown if requested
    if print_as_markdown:
        # Show the results using check mark emoji if row count equals distinct key count
        display(Markdown(row_count_string))
        display(Markdown(distinct_key_count_string))
        if row_count != distinct_key_count:
            display(Markdown("⚠️ WARNING: Unique combination of columns you listed does not equal number of rows in dataset. Try a new combination of columns or see if dataset has duplicates."))
        else:
            display(Markdown("✅ SUCCESS: Dataset granularity is verified using the columns you listed."))
    else:
        print(row_count_string)
        print(distinct_key_count_string)
        if row_count != distinct_key_count:
            print("WARNING: Unique combination of columns you listed does not equal number of rows in dataset. Try a new combination of columns or see if dataset has duplicates.")
        else:
            print("SUCCESS: Dataset granularity is verified using the columns you listed.")

    # If granularity is not verified, show the most duplicated keys and their records
    if row_count != distinct_key_count:
        # Count records per key and keep the 5 keys with the highest duplicate counts
        key_counts = dataframe['Dataset Key'].value_counts()
        top_duplicate_counts = key_counts[key_counts > 1].head(5)

        # Build a table of the key column values alongside their record counts
        duplicate_summary = (
            dataframe
            .drop_duplicates(subset=['Dataset Key'])
            .set_index('Dataset Key')
            .loc[top_duplicate_counts.index, list_of_key_columns]
            .reset_index(drop=True)
        )
        duplicate_summary['Record Count'] = top_duplicate_counts.values

        # Get the records from the original dataset for the top duplicated key(s), including ties
        max_count = top_duplicate_counts.max()
        top_keys = top_duplicate_counts[top_duplicate_counts == max_count].index
        top_duplicate_records = (
            dataframe[dataframe['Dataset Key'].isin(top_keys)]
            .sort_values('Dataset Key', kind='stable')
            .drop(columns=['Dataset Key'])
        )

        # Show the duplicate summary and records
        duplicate_summary_string = "Top " + str(len(top_duplicate_counts)) + " duplicated combinations of " + ", ".join(str(col) for col in list_of_key_columns) + ":"
        top_records_string = "Records with the most duplicated combination(s) (" + "{:,}".format(max_count) + " records each):"
        if print_as_markdown:
            display(Markdown("**" + duplicate_summary_string + "**"))
            display(duplicate_summary)
            display(Markdown("**" + top_records_string + "**"))
            display(top_duplicate_records)
        else:
            print("\n" + duplicate_summary_string)
            print(duplicate_summary.to_string(index=False))
            print("\n" + top_records_string)
            print(top_duplicate_records.to_string())

    # Set the key as the index if requested, then drop the temporary key column
    if set_key_as_index:
        dataframe.index = dataframe['Dataset Key']
    dataframe = dataframe.drop(columns=['Dataset Key'])

    # Return the DataFrame
    return dataframe

