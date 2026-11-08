
"""
Scrips to read and understand the data
"""


# Importing
import pandas as pd
pd.options.display.float_format = '{:.2f}'.format

def print_separator ():
    print ('\n', '=' * 50, '\n')


def read_data (path: str) -> pd.DataFrame:
    """
    Read a CSV file into a DataFrame
    """
    try:
        df = pd.read_csv (path)
        return df
    except FileNotFoundError:
        print (f"Error: file not found -> {path}")
        raise
    except pd.errors.EmptyDataError:
        print (f"Error: the file is empty -> {path}")
        raise
    except pd.errors.ParserError:
        print (f"Error: could not parse the file, check the CSV format -> {path}")
        raise
    except Exception as e:
        print (f"Unexpected error while reading {path}: {e}")
        raise


def get_cat_and_num_cols (df : pd.DataFrame) -> dict:
    """
    Return dict:
    ```
    {
        "num" : num_cols,
        "cat" : cat_cols
    }
    ```
    """
    num_cols = df.select_dtypes (include= 'number').columns.tolist ()
    cat_cols = df.select_dtypes (include= 'object').columns.tolist ()
    return {
        "num" : num_cols,
        "cat" : cat_cols
    }


def display_head (df : pd.DataFrame, for_row : int = 5) -> None:
    no_of_cols = df.shape [1]
    cols = df.columns.to_list ()
    j = for_row
    i = 0
    while j <= no_of_cols:
        display (df [cols [i : j]].head ()) #type:ignore
        i = j
        j += for_row


def understanding (path : str) -> None:
    df = read_data (path= path)

    print ('Shape:', df.shape)
    print_separator ()

    display_head (df)
    print_separator ()

    display (df.info ()) #type:ignore
    print_separator ()

    display (df.describe ()) #type:ignore
    print_separator ()

    cols = get_cat_and_num_cols (df)
    print ("Numerical columns:", cols ['num'])
    print ("Categorical columns:", cols ['cat'])
    print_separator ()

    for col in df.columns:
        print ('Name:', col)
        print ('No.of unique columns =', len (df [col].unique ()))
        print ('First 20 unique values:', df [col].unique ().tolist ()[:20])
        print ('\n', '-' * 50, '\n')

    print_separator ()


def display_nan_cols (df : pd.DataFrame) -> None:
    nan_cols = df.isna ().sum ()
    percentage = (nan_cols / len (df) * 100).round (2)

    missing = pd.DataFrame ({
        "missing": nan_cols,
        "percentage": percentage
    })

    missing = missing [missing ["missing"] > 0]
    missing = missing.sort_values ("missing", ascending= False)

    display (missing) #type:ignore