"""Questions with a step in the middle that is never written down. (question, middle step, answer)"""
CITY = [("Barcelona", " Spain", " Madrid"), ("Munich", " Germany", " Berlin"), ("Krakow", " Poland", " Warsaw"), ("Porto", " Portugal", " Lisbon"), ("Rotterdam", " Netherlands", " Amsterdam"),
        ("Gothenburg", " Sweden", " Stockholm"), ("Bergen", " Norway", " Oslo"), ("Casablanca", " Morocco", " Rabat"), ("Mombasa", " Kenya", " Nairobi"), ("Toronto", " Canada", " Ottawa"),
        ("Cusco", " Peru", " Lima"), ("Medellin", " Colombia", " Bog"), ("Valparaiso", " Chile", " Santiago"), ("Shanghai", " China", " Beijing"), ("Karachi", " Pakistan", " Islam"),
        ("Alexandria", " Egypt", " Cairo"), ("Thessaloniki", " Greece", " Athens"), ("Salzburg", " Austria", " Vienna"), ("Geneva", " Switzerland", " Bern"), ("Antwerp", " Belgium", " Brussels"),
        ("Cork", " Ireland", " Dublin"), ("Milan", " Italy", " Rome"), ("Lyon", " France", " Paris"), ("Osaka", " Japan", " Tokyo"), ("Sydney", " Australia", " Canberra"),
        ("Lviv", " Ukraine", " Kyiv"), ("Saint Petersburg", " Russia", " Moscow"), ("Istanbul", " Turkey", " Ankara"), ("Mumbai", " India", " New"), ("Aarhus", " Denmark", " Copenhagen")]
CAPITAL = [("Vienna", " Austria", " German"), ("Cairo", " Egypt", " Arabic"), ("Tehran", " Iran", " Persian"), ("Santiago", " Chile", " Spanish"), ("Lima", " Peru", " Spanish"), ("Athens", " Greece", " Greek"),
           ("Ankara", " Turkey", " Turkish"), ("Warsaw", " Poland", " Polish"), ("Budapest", " Hungary", " Hungarian"), ("Lisbon", " Portugal", " Portuguese"), ("Tokyo", " Japan", " Japanese"),
           ("Kyiv", " Ukraine", " Ukrainian"), ("Hanoi", " Vietnam", " Vietnamese"), ("Amsterdam", " Netherlands", " Dutch"), ("Copenhagen", " Denmark", " Danish"), ("Stockholm", " Sweden", " Swedish"),
           ("Helsinki", " Finland", " Finnish"), ("Rome", " Italy", " Italian"), ("Bucharest", " Romania", " Romanian"), ("Moscow", " Russia", " Russian"), ("Brasilia", " Brazil", " Portuguese"), ("Bangkok", " Thailand", " Thai")]
OTHER = [("The young of the animal that barks is called a", " dog", " puppy"), ("The young of the animal that says meow is called a", " cat", " kitten"), ("The young of the animal that gives us wool is called a", " sheep", " lamb"),
         ("The colour of the long curved fruit that monkeys love is", " banana", " yellow"), ("The number of legs on the animal that spins webs is", " spider", " eight"), ("The planet known for its rings is named after the Roman god of", " Saturn", " agriculture"),
         ("The author of the play about two young lovers from feuding families in Verona is William", " Romeo", " Shakespeare"), ("The metal whose chemical symbol is Fe has a surface that turns", " iron", " red"),
         ("The gas that plants take in from the air is made of oxygen and", " carbon", " carbon"), ("The young of the animal known as the king of the jungle is called a", " lion", " cub"), ("The colour of the precious stone found in oysters is usually", " pearl", " white"),
         ("The country shaped like a boot has a capital called", " Italy", " Rome"), ("The language spoken in the country that built the Great Wall is", " China", " Chinese"), ("The currency of the country where kangaroos live is the", " Australia", " Australian")]
ITEMS = [(f"The capital of the country where the city of {c} is located is", m, a) for c, m, a in CITY] + [(f"The main language spoken in the country whose capital is {c} is", m, a) for c, m, a in CAPITAL] + [o for o in OTHER if o[1] != o[2]]
# sums with a step in the middle; only for models that read a whole number as one token
SUMS = [(a, b, c) for a, b, c in [(13, 8, 2), (17, 6, 3), (24, 11, 2), (9, 16, 4), (31, 12, 2), (14, 19, 3), (22, 18, 5), (27, 15, 2), (36, 14, 3), (11, 12, 6), (45, 25, 2), (18, 13, 4), (52, 17, 2), (28, 23, 3), (16, 15, 5),
        (33, 28, 2), (19, 14, 6), (41, 26, 3), (12, 17, 7), (63, 24, 2), (38, 19, 4), (21, 34, 3), (47, 16, 5), (29, 27, 2), (15, 26, 8), (54, 32, 3), (23, 49, 2), (37, 25, 4), (26, 13, 9), (72, 19, 2)]]
SUM_ITEMS = [(f"5 + 3 = 8\n({3} + {4}) * 2 = 14\n({a} + {b}) * {c} = ", str(a + b), str((a + b) * c)) for a, b, c in SUMS]
