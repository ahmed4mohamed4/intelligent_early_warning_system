
import pandas as pd

print ('Go...')

df = pd.read_csv("../data/mimic-iv-3.1/icu/chartevents.csv", nrows= 1000)

print (df.head ())

