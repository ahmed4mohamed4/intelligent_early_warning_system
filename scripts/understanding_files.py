
"""
Scrips to read and understand the data
"""

# Importing
import pandas as pd
pd.options.display.float_format = '{:.2f}'.format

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


def display_head (df: pd.DataFrame, for_cols: int = 5) -> None:
    print ("Show head rows:")

    no_of_cols = df.shape [1]

    if for_cols <= 0:
        raise ValueError ("for_cols must be greater than 0")

    if no_of_cols <= for_cols:
        display (df.head ()) #type:ignore
        return

    cols = df.columns.to_list () 

    i = 0
    while i < no_of_cols:
        j = i + for_cols

        display (df [cols [i:j]].head ()) #type:ignore

        i = j



def understanding (path : str, n_rows : int = -1) -> None:

    df = read_data (path= path, n_rows= n_rows)

    print ("=====> Dataset Overview <=====\n")

    print ('Shape:', df.shape)
    print_separator ()

    print ('Columns name:', df.columns.tolist ())
    print_separator ()


    display_head (df)
    print_separator ()

    print("Statistical Summary")
    display (df.describe (include= "all").T) #type:ignore
    print_separator()

    print ("Missing Values")

    missing = pd.DataFrame ({
        "Missing Count": df.isnull ().sum (),
        "Missing Percentage": df.isnull ().mean () * 100
    })

    missing = missing [missing ["Missing Count"] > 0]

    missing = missing.sort_values (
        by= "Missing Count",
        ascending= False
    )

    display (missing) # type:ignore
    print_separator ()

    print ("Duplicated Rows:", df.duplicated ().sum ())
    print_separator ()

    print ("Unique Values")
    unique = pd.DataFrame ({
        "Unique Count": df.nunique (),
        "Unique Percentage": df.nunique () / len (df) * 100
    })
    display (unique) #type:ignore
    print_separator ()
