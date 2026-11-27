The manifests are Parquet files written with
`DataFrame.to_parquet(..., index=False)` (pyarrow) and read with
`pd.read_parquet`. Store list cells as native Parquet list columns; never encode
a whole list as one string (such as `"['a', 'b']"`) or as JSON.Do not use struct
columns. Keep one consistent element type per list column and one consistent dtype per
scalar column.
