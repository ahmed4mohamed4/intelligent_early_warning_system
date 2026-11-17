"""
Scrips has some func for individual preprocessing on data files
"""

# Importing
import pandas as pd



def print_separator ():
    """
    Just print separator
    """
    print ('\n', '=' * 50, '\n')

def read_data (path: str, n_rows : int) -> pd.DataFrame:
    """
    Read a CSV file into a DataFrame
    """

    try:
        if n_rows == -1:
            df = pd.read_csv (path)
        else:
            df = pd.read_csv (path, nrows= n_rows)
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




def is_duplicated (df : pd.DataFrame) -> int:
    return df.duplicated ().sum ()


def is_all_pk_unique (df : pd.DataFrame, pk : str) -> bool:
    return len (df [pk]) == df [pk].nunique ()


def nans (df: pd.DataFrame):
    """
    Return a summary of missing values by column.

    The summary contains the missing-value count and percentage for each
    column that has at least one missing value. It returns a friendly message
    if the DataFrame has no missing values.
    """
    nan_cols = df.isna ().sum ()
    percentage = (nan_cols / len (df) * 100).round (2)

    missing = pd.DataFrame ({
        "missing": nan_cols,
        "percentage": percentage
    })

    missing = missing [missing ["missing"] > 0]
    missing = missing.sort_values ("missing", ascending= False)

    return missing if len (missing) else "No nan 🥳"


def show_some_unique_values (df : pd.DataFrame, n : int = 4, cols : str = 'all'):
    if cols == 'all':
        
        for col in df.select_dtypes (include= 'all'):
            print ('Col name:', col)
            print ('No.of unique values:', df [col].nunique ())
            print (f'First {n} unique values:', df [col].unique ().tolist () [:n])
            print ('-' * 30, '\n')
    else:
        for col in df.select_dtypes (include= ''):
            print ('Col name:', col)
            print ('No.of unique values:', df [col].nunique ())
            print (f'First {n} unique values:', df [col].unique ().tolist () [:n])
            print ('-' * 30, '\n')

def calc_lower_upper_bound (
        df : pd.DataFrame, col : str,
        lower_bound : float = None, upper_bound : float = None
        ):

    Q1 = df [col].quantile (0.25)
    Q3 = df [col].quantile (0.75)

    IQR = Q3 - Q1

    if lower_bound is None:
        lower_bound = Q1 - 1.5 * IQR

    if upper_bound is None:
        upper_bound = Q3 + 1.5 * IQR

    return lower_bound, upper_bound


def to_csv (path : str, df : pd.DataFrame):
    df.to_csv (path, index= False)