"""Short club names for tables and charts: "Inter", not "FC Internazionale Milano"."""

SPECIAL = {
    "acf-fiorentina": "Fiorentina", "aek-athens": "AEK Athens", "apoel": "APOEL",
    "athletic-bilbao": "Athletic Club", "atletico-madrid": "Atlético Madrid",
    "austria-wien": "Austria Wien", "az": "AZ", "bate-borisov": "BATE Borisov",
    "bayer-leverkusen": "Leverkusen", "bayern-munchen": "Bayern München",
    "besiktas": "Beşiktaş", "bodo-glimt": "Bodø/Glimt", "borussia-dortmund": "Dortmund",
    "brugge": "Club Brugge", "bsc-young-boys": "Young Boys", "cfr-cluj": "CFR Cluj",
    "cska-moskva": "CSKA Moskva", "dynamo-kyiv": "Dynamo Kyiv", "eintracht-frankfurt": "Frankfurt",
    "fenerbahce": "Fenerbahçe", "lask-linz": "LASK",
    "ferencvarosi-tc": "Ferencváros", "istanbul-basaksehir": "Başakşehir", "kaa-gent": "Gent",
    "kobenhavn": "København", "krc-genk": "Genk", "lille-osc": "Lille",
    "malmo-ff": "Malmö", "malaga": "Málaga", "manchester-city": "Man City",
    "manchester-united": "Man United", "monchengladbach": "Gladbach",
    "newcastle-united": "Newcastle", "ogc-nice": "Nice", "otelul-galati": "Oțelul Galați",
    "pafos": "Pafos", "psg": "PSG", "psv": "PSV", "qarabag": "Qarabağ", "rb-leipzig": "Leipzig",
    "real-betis-balompie": "Betis", "rsc-anderlecht": "Anderlecht", "sporting-cp": "Sporting CP",
    "stade-rennais": "Rennes", "steaua-fcsb": "FCSB", "tottenham-hotspur": "Tottenham",
    "union-sg": "Union SG", "vfb-stuttgart": "Stuttgart", "vfl-wolfsburg": "Wolfsburg",
    "viktoria-plzen": "Viktoria Plzeň", "rc-celta-vigo": "Celta", "slavia-praha": "Slavia Praha",
    "shakhtar-donetsk": "Shakhtar", "crvena-zvezda": "Crvena zvezda",
}  # fmt: skip


def short_name(team_id: str) -> str:
    return SPECIAL.get(team_id, team_id.replace("-", " ").title())
