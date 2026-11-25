The manifests are Parquet files written with
`DataFrame.to_parquet(..., index=False)` (pyarrow) and read with
`pd.read_parquet`. Store list cells as native Parquet list columns; never encode
a whole list as one string (such as `"['a', 'b']"`) or as JSON. Text values
themselves are ordinary string cells or string list elements. Do not use struct
columns: where a skill specifies a list of dictionaries, store one aligned list
column per key instead, named `<list>_<key>` (e.g. `spans_start_char`,
`spans_end_char`, `spans_label`), so that the same index refers to the same item.
Keep one consistent element type per list column and one consistent dtype per
scalar column.
