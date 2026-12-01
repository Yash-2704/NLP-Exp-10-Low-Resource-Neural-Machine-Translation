"""Language table. Codes match the experiment's `src/common.py` exactly."""

EN = "eng_Latn"

# our short code -> (NLLB-style code, display name, script)
LANGUAGES = {
    "as":   ("asm_Beng", "Assamese",  "Bengali"),
    "njz":  ("njz_Latn", "Nyishi",    "Latin"),
    "lus":  ("lus_Latn", "Mizo",      "Latin"),
    "kha":  ("kha_Latn", "Khasi",     "Latin"),
    "mni":  ("mni_Beng", "Manipuri",  "Bengali"),
    "mtei": ("mni_Mtei", "Meitei",    "Meitei Mayek"),
    "brx":  ("brx_Deva", "Bodo",      "Devanagari"),
    "tgj":  ("tgj_Latn", "Tagin",     "Latin"),
    "trp":  ("trp_Latn", "Kokborok",  "Latin"),
    "nag":  ("nag_Latn", "Nagamese",  "Latin"),
    "mjw":  ("mjw_Latn", "Karbi",     "Latin"),
}

CODES = {k: v[0] for k, v in LANGUAGES.items()}
