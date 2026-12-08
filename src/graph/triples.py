"""Hand-extracted (subject, relation, object) triples for the knowledge graph.

Source: first paragraph of the English Wikipedia article "Arenal Volcano"
(see ``src.data.wikipedia.first_paragraph``). Relations use one to three words.
"""

Triple = tuple[str, str, str]

ARENAL_TRIPLES: list[Triple] = [
    ("Arenal Volcano", "Spanish name", "Volcán Arenal"),
    ("Arenal Volcano", "is a", "stratovolcano"),
    ("Arenal Volcano", "is", "recently active"),
    ("Arenal Volcano", "is", "andesitic"),
    ("Arenal Volcano", "located in", "north-western Costa Rica"),
    ("Arenal Volcano", "northwest of", "San José"),
    ("Arenal Volcano", "distance", "90 km (56 mi)"),
    ("Arenal Volcano", "in province", "Alajuela"),
    ("Arenal Volcano", "in canton", "San Carlos"),
    ("Arenal Volcano", "in district", "La Fortuna"),
    ("Arenal Volcano", "height", "1,633 metres (5,358 ft)"),
    ("Arenal Volcano", "shape", "conical"),
    ("Arenal Volcano", "has", "crater"),
    ("crater", "diameter", "140 metres (460 ft)"),
    ("Arenal Volcano", "considered", "young volcano"),
    ("Arenal Volcano", "estimated age", "less than 7,500 years"),
    ("Arenal Volcano", "also known as", "Pan de Azúcar"),
    ("Arenal Volcano", "also known as", "Canaste"),
    ("Arenal Volcano", "also known as", "Volcan Costa Rica"),
    ("Arenal Volcano", "also known as", "Volcan Río Frío"),
    ("Arenal Volcano", "also known as", "Guatusos Peak"),
]

# The same facts with each name written as the paragraph writes it, the way an
# assistant usually returns them in round 2. Round 4 cleans these names up:
# "Arenal", "Arenal Volcano" and "The Arenal volcano" are one volcano, but
# "Costa Rica" (the country) and "Volcan Costa Rica" (a name of the volcano) are not.
ARENAL_RAW_TRIPLES: list[Triple] = [
    ("Arenal Volcano", "Spanish name", "Volcán Arenal"),
    ("Arenal Volcano", "is a", "stratovolcano"),
    ("Arenal Volcano", "located in", "Costa Rica"),
    ("Arenal Volcano", "northwest of", "San José"),
    ("Arenal Volcano", "in province", "Alajuela"),
    ("Arenal Volcano", "in canton", "San Carlos"),
    ("Arenal Volcano", "in district", "La Fortuna"),
    ("The Arenal volcano", "stands", "1,633 metres"),
    ("The Arenal volcano", "has", "crater"),
    ("crater", "diameter", "140 metres"),
    ("Arenal", "considered", "young volcano"),
    ("Arenal", "estimated age", "7,500 years"),
    ("Arenal", "also known as", "Pan de Azúcar"),
    ("Arenal", "also known as", "Canaste"),
    ("Arenal", "also known as", "Volcan Costa Rica"),
    ("Arenal", "also known as", "Volcan Río Frío"),
    ("Arenal", "also known as", "Guatusos Peak"),
]
