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
