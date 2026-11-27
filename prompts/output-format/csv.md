The manifests are UTF-8 CSV files with a header row, written with
`DataFrame.to_csv(..., index=False)`. Serialize list cells as valid Python list
literals and read them safely with `ast.literal_eval`, never `eval()`.
