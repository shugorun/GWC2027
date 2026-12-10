"""Name the folder of the check with the English nodes of both dictionaries.

scripts/comparison/06_check_english_nodes.py writes into
<results dir>/comparison/english_nodes_check/<share>/:

- differences.tsv: the columns of normalization_io.DIFFERENCES_HEADER,
  one row per pair of english_nodes.ENGLISH_NODE_PAIRS (jwn, then pwn) and
  analysis (self_comparison.SELF_ANALYSES, in that order). A direction
  named english_nodes has PWN with its English nodes only; jwn_to_wkt is
  that of wiktionary_jwn. The self index of jwn_to_pwn is the self
  comparison of PWN with its English nodes only.
- p_values.tsv: the columns of normalization_io.P_VALUES_HEADER, one row
  per pair, analysis and direction, in the same order.

Numbers have six decimals; a measure that is not defined is written
"undefined".
"""

ENGLISH_NODES_CHECK_DIR = "english_nodes_check"
