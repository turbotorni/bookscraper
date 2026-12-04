import re

def map_to_main_category(term: str) -> str:
    t = term.strip()

    # ---------- SPECIFIC GENRES FIRST (these must beat generic "Fiction") ----------
    # Science Fiction  -- catch before generic Fiction
    if re.search(r'\bScience fiction\b', t, re.I):
        return "Science Fiction"
    if re.search(r'\b(Space flight|Space stations?|Asteroids?|Extrasolar planets?|'
                 r'Extraterrestrial beings?|Aliens?|Androids?|Cyborgs?|Robots?|'
                 r'Artificial Intelligence|Cyberpunk|Cybernetics|Dystopia|Dystopias?|'
                 r'Apocalyptic|Time travel|Cryonics|Cryptobiosis|Cloning)\b', t, re.I):
        return "Science Fiction"

    # Fantasy
    if re.search(r'\b(Fantasy|Dragons?|Fairies|Fae|Magic|Mythical|Arthurian|'
                 r'Alternate History|Alternative histories|Epic Fantasy|Dark Fantasy|'
                 r'Christian Fantasy|Fairy Tale Retellings|Dungeons and Dragons|'
                 r'Darkover|Cthulhu Mythos|Doctor Who)\b', t, re.I):
        return "Fantasy"

    # Horror / Gothic / Supernatural
    if re.search(r'\b(Horror|Gothic|Ghosts?|Haunted|Apparitions?|Demons?|Demonology|'
                 r'Devil|Antichrist|Vampires?|Dracula|Werewolves?|Zombies?|'
                 r'Supernatural|Paranormal|Occult|Esoterica|Witchcraft|'
                 r'Body snatching|Monsters?)\b', t, re.I):
        return "Horror / Gothic / Supernatural"

    # Mystery / Detective / Crime
    if re.search(r'\b(Detective|Detectives|Mystery|Crime|Criminals?|Criminal investigation|'
                 r'Criminology|Criminal psychology|Murder|Assassination|Assassins?|'
                 r'Burglars?|Burglary|Robbery|Robberies|Bank robberies|Extortion|'
                 r'Embezzlement|Counterfeits?|False arrest|False imprisonment|Escapes?|'
                 r'Prisons?|Police)\b', t, re.I):
        return "Mystery / Detective / Crime"

    # Western
    if re.search(r'\b(Western|Westerns|Cowboys?|Cowgirls?|Cattle drives?|Cattle stealing|'
                 r'Outlaws?|Frontier and pioneer life|Wild West|Billy, the Kid|'
                 r'Calamity Jane|Buffalo Bill)\b', t, re.I):
        return "Western"

    # ---------- Romance (enhanced) ----------
    # Match "Romance" as a word but NOT "Romanticism" / "Roman" / "Romance languages"
    if re.search(r'\bRomance\b(?!\s+languages|\s+philology)', t, re.I) \
       and not re.search(r'\bRomanticism\b', t, re.I):
        return "Romance"

    # Explicit romance-named terms
    if re.search(
        r'\b('
        r'Love stories|Love story|Romance fiction|Romantic fiction|'
        r'Romantic novel|Romantic novels|Novel of manners|Sentimental fiction|'
        r'Category Romance|Chick lit|Chick Lit|'
        r'Historical Romance|Contemporary Romance|Paranormal Romance|'
        r'Fantasy Romance|Science Fiction Romance|Sci[- ]?Fi Romance|'
        r'Erotic Romance|Clean Romance|Sweet Romance|Inspirational Romance|'
        r'Christian Romance|Amish Romance|Regency Romance|Victorian Romance|'
        r'Scottish Romance|Highland Romance|Time[- ]Travel Romance|'
        r'Gothic Romance|Romantic Suspense|Romantic Comedy|Rom[- ]?Com|'
        r'Second Chance Romance|Friends to Lovers|Enemies to Lovers|'
        r'Marriage of Convenience|Fake Relationship|Forbidden Love|'
        r'M M Romance|M/M Romance|F/F Romance|FF Romance|LGBT Romance|'
        r'LGBTQ Romance|Bisexual Romance|Gay Romance|Lesbian Romance|'
        r'Young Adult Romance|YA Romance|New Adult Romance|NA Romance|'
        r'Novella Romance|African American Romance|Black Romance|'
        r'Interracial Romance|Multicultural Romance|Sports Romance|'
        r'Military Romance|Small Town Romance|Cowboy Romance|'
        r'Billionaire Romance|Rockstar Romance|Celebrity Romance|'
        r'Medical Romance|Firefighter Romance|Police Romance|'
        r'Bodyguard Romance|Mafia Romance|Dark Romance|'
        r'Reverse Harem|Why Choose|Menage|Ménage|BDSM|Erotica'
        r')\b', t, re.I):
        return "Romance"

    # Marriage / courtship / wedding vocabulary (older Gutenberg metadata)
    if re.search(
        r'\b(Courtship|Betrothal|Elopement|Bridal|Bridegroom|'
        r'Wedding|Weddings|Bride|Brides|'
        r'Love triangle|Falling in love|First love|True love|'
        r'Happily Ever After|HEA|Swoon|Swoony|Heartwarming|Heart-warming|'
        r'Passion|Seduction|Attraction)\b', t, re.I):
        return "Romance"

    # Bare "Love" as a term is usually romance in Gutenberg/Goodreads metadata,
    # but guard against religious "Love of God" / "God is love" style terms.
    if re.fullmatch(r'\s*Love\s*', t, re.I):
        return "Romance"

    # Adventure / Action
    if re.search(r'\b(Adventure|Action|Action and adventure fiction|Buccaneers?|Pirates?|'
                 r'Castaways?|Shipwrecks?|Survival|Airplane crash survival|'
                 r'Wilderness survival|Explorers?|Discoveries in geography|'
                 r'Voyages and travels)\b', t, re.I):
        return "Adventure / Action"

    # Historical Fiction
    if re.search(r'Historical fiction', t, re.I):
        return "Historical Fiction"
    if re.search(r'-- History -- .* -- Fiction', t, re.I):
        return "Historical Fiction"
    if re.search(r'\b(Civil War|American Civil War|Civil War History|Civil War Confederacy|'
                 r'Civil War Eastern Theater|Civil War Navy|World War I|World War II|WWI|WWII|'
                 r'Revolutionary War|American Revolution|American Revolutionary War|'
                 r'Regency|Victorian|Edwardian|Elizabethan Period)\b', t, re.I):
        return "Historical Fiction"
    if re.search(r'\b(11th|12th|13th|14th|16th|17th|18th|19th|20th|21st) Century\b', t, re.I):
        return "Historical Fiction"

    # ---------- NOW generic Fiction is safe ----------
    if re.search(r'\bFiction\b', t, re.I):
        return "Fiction"
    if re.search(r'\bNovels?\b', t, re.I) or re.search(r'\bBildungsromans?\b', t, re.I):
        return "Fiction"
    if re.search(r'\b(Short stories|Adventure stories|Christmas stories|College stories|'
                 r'Baseball stories|Boxing stories|Cricket stories|Easter stories|'
                 r'Ghost stories|Horror tales|Hunting stories|Nature stories|Sea stories|'
                 r'Sports stories|Western stories|War stories)\b', t, re.I):
        return "Fiction"
    if re.search(r'\b(Classic Literature|Classics|American Classics|Contemporary|Literary)\b', t, re.I):
        return "Fiction"
    if re.search(r'Coming Of Age', t, re.I):
        return "Fiction"

    # ---------- everything else (unchanged, condensed) ----------
    if re.search(r'\b(Juvenile|Children\'s|Childrens|Young Adult|YA|Teen|Chapter Books|'
                 r'1st Grade|2nd Grade|Picture books|Alphabet books|Toy and movable books|'
                 r'Childrens Classics)\b', t, re.I):
        return "Children's / Juvenile / Young Adult"

    if re.search(r'\b(Biography|Autobiography|Autobiographies|Biography Memoir|Memoir|'
                 r'Diaries|Diary|Correspondence|Letters|-- Biography|-- Correspondence|'
                 r'-- Diaries|-- Childhood and youth|-- Homes and haunts|'
                 r'Biographical fiction|Biographical poetry)\b', t, re.I):
        return "Biography / Memoir / Autobiography"

    if re.search(r'\b(History|Ancient History|American History|Civil War History|Church History|'
                 r'European History|World History|Civilization -- History|Economic history|'
                 r'Military history|Archaeology|Antiquities)\b', t, re.I):
        return "History"
    if re.search(r'-- History\b', t, re.I):
        return "History"

    if re.search(r'\b(Poetry|Poems|Poets?|Epic poetry|Didactic poetry|Fairy poetry|'
                 r'Ballads|Songs|Hymns|Sonnet|Odes?|-- Poetry)\b', t, re.I):
        return "Poetry"

    if re.search(r'\b(Drama|Plays|Theater|Theatre|Comedy|Comedy plays|Tragedy|Farces|'
                 r'Burlesques|Burlesque|Ballad operas|Librettos|-- Drama)\b', t, re.I):
        return "Drama / Plays"

    if re.search(r'\b(Humor|Humour|Wit and humor|Satire|Parodies|Parody|Comics?|Comix|'
                 r'Cartoon|Caricatures and cartoons|Comic Book|Comics Manga|'
                 r'Bande Dessinée|Anecdotes|Puns)\b', t, re.I):
        return "Humor / Satire"

    if re.search(r'\b(Religion|Religious|Theology|Doctrines|Sermons|Prayers|Devotional|'
                 r'Devotions|Meditations|Apologetics|Christian|Christianity|Christian life|'
                 r'Christian Living|Christian Non Fiction|Christian Fiction|Bible|Bible\.|'
                 r'Old Testament|New Testament|Apocrypha|Gospels|Epistles|Catholic|'
                 r'Catholic Church|Protestant|Anglican|Baptists|Methodists|Presbyterian|'
                 r'Quaker|Lutheran|Church of England|Church of Scotland|Church of Ireland|'
                 r'Judaism|Islam|Buddhism|Hinduism|Bahai Faith|Bahá\'u\'lláh|Sikhism|'
                 r'Zoroastrianism|Spirituality|Mysticism|Occult|Saints?|Christian saints|'
                 r'Martyrs?|Apostles?|Popes?|Clergy)\b', t, re.I):
        return "Religion / Spirituality / Theology"

    if re.search(r'\b(Philosophy|Ethics|Aesthetics|Logic|Metaphysics|Epistemology|'
                 r'Empiricism|Rationalism|Stoicism|Cynicism|Psychology|Psychoanalysis|'
                 r'Behavior|Child psychology|Educational psychology|Ethnopsychology|'
                 r'Consciousness|Emotion|Empathy|Attention|Memory|Intelligence|'
                 r'Conduct of life|Character|Courage|Cheerfulness|Consolation|Contentment|'
                 r'Diligence|Duty|Etiquette|Courtesy|Virtue|Vices|Self-help|Self-improvement)\b',
                 t, re.I):
        return "Philosophy / Psychology / Ethics"

    if re.search(r'\b(Sociology|Social conditions|Social life and customs|Social aspects|'
                 r'Social psychology|Social problems|Social justice|Politics|'
                 r'Politics and government|Political science|Political|Government|'
                 r'Democracy|Republic|Monarchy|Aristocracy|Oligarchy|Communism|Socialism|'
                 r'Anarchism|Fascism|Nationalism|Imperialism|Colonialism|Colonization|'
                 r'Law|Legal|Constitutional law|Constitutional history|Criminal law|'
                 r'Civil rights|Human rights|Women\'s rights|Suffrage|Economics|'
                 r'Economic conditions|Economic history|Capitalism|Commerce|Trade|Banking|'
                 r'Finance|Money|Currency|Taxation|Labor|Working class|Slavery|'
                 r'Enslaved persons|Abolitionists|Antislavery movements|Education|Schools|'
                 r'Universities|Teaching|Students|Curriculum|Anthropology|Ethnology|'
                 r'Ethnography|Customs|Manners and customs|Cultural Studies|Culture|'
                 r'Civilization|Feminism|Gender|Women|Men|Marriage|Family|Family life|'
                 r'Divorce|Adoption|Birth control|Abortion)\b', t, re.I):
        return "Social Sciences / Society / Politics"

    if re.search(r'\b(Science|Natural history|Nature|Biology|Botany|Zoology|Geology|'
                 r'Chemistry|Physics|Astronomy|Mathematics|Geometry|Algebra|Calculus|'
                 r'Statistics|Evolution|Genetics|Anatomy|Physiology|Medicine|Diseases?|'
                 r'Health|Nutrition|Diet|Exercise|Ecology|Environment|Environmental protection|'
                 r'Conservation|Climate Change|Climate change mitigation|Deserts?|'
                 r'Desertification|Earthquakes?|Volcanoes?|Weather|Meteorology|Animals?|Birds?|'
                 r'Fishes?|Insects?|Plants?|Flowers?|Trees?|Forests?|Gardening|Agriculture|'
                 r'Farming|Horticulture|Technology|Engineering|Computers?|Computer Science|'
                 r'Artificial Intelligence|Electronics|Electricity|Machinery|Inventions?|'
                 r'Inventors?|Aeronautics|Aviation|Space)\b', t, re.I):
        return "Nature / Environment / Science"

    if re.search(r'\b(Art|Art History|Art criticism|Art and Photography|Art Design|Arts|'
                 r'Arts and crafts movement|Decorative arts|Design|Drawing|Painting|'
                 r'Sculpture|Prints|Color|Composition \(Art\)|Music|Musicians?|Composers?|'
                 r'Songs?|Classical Music|Opera|Jazz|Blues|Folk music|Band music|Choirs?|'
                 r'Conducting|Piano|Violin|Guitar|Architecture|Buildings?|Cathedrals?|'
                 r'Castles?|Houses|Dwellings?|City planning|Urban design|Photography|'
                 r'Photographs?|Pictorial works|Dance|Dancers?|Ballet|Choreography|Theater|'
                 r'Acting|Actors?|Actresses?|Stage|Film|Cinema|Animated films|'
                 r'Animation \(Cinematography\))\b', t, re.I):
        return "Arts / Music / Architecture / Photography"

    if re.search(r'\b(Literature|Literary|Literary criticism|Criticism|Theory|Semiotics|'
                 r'Rhetoric|Style|Versification|Authorship|Creative writing|Publishing|'
                 r'Book industries and trade|Books|Books and reading|Book collecting|'
                 r'Bibliography|American literature|English literature|Canadian literature|'
                 r'Australian literature|African literature|Asian literature|'
                 r'European literature|Chinese Literature|Japanese Literature|'
                 r'Arabic literature|Persian literature|Russian literature|Latin literature|'
                 r'Greek literature|Authors?|Poets?|Dramatists?|Novelists?|Writers?|'
                 r'Journalists?|Essayists?|Letters|Correspondence|Diaries|Journals|'
                 r'Notebooks)\b', t, re.I):
        return "Literature / Criticism / Writing"

    if re.search(r'\b(Travel|Travels|Voyages and travels|Description and travel|Guidebooks|'
                 r'Tours?|Journeys?|Expeditions?|Geography|Geographical|Gazetteers?|Maps?|'
                 r'Atlases?|World|Countries|Cities and towns|Villages?|Regions?)\b', t, re.I):
        return "Travel / Geography / Places"

    if re.search(r'\b(Cooking|Cookbooks|Cookery|Recipes|Baking|Beverages|Food|Nutrition|'
                 r'Diet|Culinary|Confectionery|Chocolate|Cheese|Bread|Coffee|Tea|Wine|Beer|'
                 r'Ale|Home economics|Housekeeping|Interior decoration|Decoration and ornament|'
                 r'Furniture|Dwellings?|Housing|Gardening|Horticulture|Plants?|Flowers?|'
                 r'Vegetables?|Fruit|Herbs?|Sewing|Embroidery|Knitting|Crochet|Crocheting|'
                 r'Quilting|Needlework|Costume|Fashion|Clothing and dress|Dressmaking)\b',
                 t, re.I):
        return "Cooking / Food / Home"

    if re.search(r'\b(Sports?|Athletics?|Baseball|Basketball|Football|Soccer|Cricket|Boxing|'
                 r'Boxing stories|Wrestling|Running|Marathon|Olympics|Golf|Tennis|Hockey|'
                 r'Swimming|Skiing|Climbing|Mountaineering|Games|Chess|Card games|Card tricks|'
                 r'Puzzles?|Crosswords?|Gambling|Casinos|Recreation|Leisure|Amusements|'
                 r'Hobbies|Collectors and collecting|Stamp collecting|Coin collecting|'
                 r'Fishing|Hunting|Big game hunting|Archery|Bow and arrow|Falconry|Camping|'
                 r'Hiking|Boating|Canoes and canoeing|Sailing|Cycling|Bicycle touring)\b',
                 t, re.I):
        return "Sports / Recreation / Games"

    if re.search(r'\b(Transportation|Railroads?|Railways?|Trains?|Automobiles?|'
                 r'Automobile travel|Buses?|Trams?|Ships?|Boats and boating|Steamboats?|'
                 r'Airships?|Airplanes?|Aeronautics|Aviation|Space flight|Military|Army|Navy|'
                 r'Air Force|Marines?|Soldiers?|Sailors?|Airmen|Veterans?|Military history|'
                 r'Military leadership|Battles?|Campaigns?|Wars?|War|Weapons?|Firearms|'
                 r'Artillery|Tanks?|Bombs?|Atomic bomb|World War I|World War II|Civil War|'
                 r'Revolutionary War|War of 1812|Mexican War|Spanish-American War|'
                 r'Crimean War|Boer War|Vietnam War|Korean War|Gulf War|Espionage|Spies|'
                 r'Intelligence|Secret service|Guerrilla warfare|Terrorism)\b', t, re.I):
        return "Transportation / Military / War"

    if re.search(r'\b(Law|Legal|Courts?|Judges?|Lawyers?|Trials?|'
                 r'Trials, litigation, etc\.|Criminal law|Civil law|Constitutional law|'
                 r'International law|Maritime law|Military law|Government|Politics|'
                 r'Public administration|Administrative agencies|Civil service|Diplomacy|'
                 r'Diplomats?|Foreign relations|Embassies|Treaties?|Citizenship|Immigration|'
                 r'Emigration and immigration|Naturalization|Aliens|Refugees?|Police|'
                 r'Law enforcement|Prisons?|Punishment|Death penalty|Capital punishment)\b',
                 t, re.I):
        return "Law / Government / Public Administration"

    if re.search(r'\b(Business|Businesspeople|Businessmen|Businesswomen|Entrepreneurship|'
                 r'Commerce|Trade|Industry|Industries|Manufacturing|Factories|Factory system|'
                 r'Management|Marketing|Advertising|Sales|Retail|Department stores|'
                 r'Economics|Economic|Finance|Banking|Banks and banking|Money|Currency|'
                 r'Investments|Stocks|Bonds|Real estate|Insurance|Accounting|Bookkeeping|'
                 r'Budget|Taxation|Tariff|Labor|Wages|Working class|Labor unions|Strikes|'
                 r'Unemployment|Capitalism|Socialism|Communism|Mercantilism|Physiocracy)\b',
                 t, re.I):
        return "Business / Economics / Finance"

    if re.search(r'\b(Technology|Engineering|Civil engineering|Mechanical engineering|'
                 r'Electrical engineering|Chemical engineering|Industrial arts|Manufacturing|'
                 r'Machinery|Tools|Inventions?|Inventors?|Patents?|Agriculture|Farming|'
                 r'Farm life|Farmers?|Crops?|Livestock|Cattle|Sheep|Poultry|Horses|Dogs|'
                 r'Beekeeping|Bee culture|Aquaculture|Fishing|Forestry|Horticulture|Mining|'
                 r'Mines and mining|Coal mines and mining|Gold mines and mining|'
                 r'Silver mines and mining|Copper mines and mining|Iron mines and mining|'
                 r'Quarries|Petroleum|Oil|Gas|Construction|Building|Architecture|Carpentry|'
                 r'Masonry|Plumbing|Electricity)\b', t, re.I):
        return "Technology / Engineering / Agriculture"

    if re.search(r'\b(Medicine|Medical|Health|Diseases?|Illness|Sick|Patients?|Hospitals?|'
                 r'Nurses?|Nursing|Doctors?|Physicians?|Surgeons?|Surgery|Dentistry|'
                 r'Dentists?|Pharmacology|Pharmacy|Drugs?|Drug abuse|Drug addicts?|'
                 r'Alcoholism|Alcoholics?|Smoking|Tobacco|Anatomy|Physiology|Human body|Body|'
                 r'Brain|Heart|Blood|Nutrition|Diet|Diet in disease|Exercise|Physical fitness|'
                 r'Yoga|Massage|Alternative medicine|Herbs -- Therapeutic use|Homeopathy|'
                 r'Chiropractic|Mental health|Psychiatry|Psychology|Depression|Anxiety|'
                 r'Stress|Trauma|Grief|Death|Dying|Bereavement|Suicide)\b', t, re.I):
        return "Medicine / Health / Body"

    if re.search(r'\b(Reference|Encyclopedias and dictionaries|Dictionaries|Encyclopedias|'
                 r'Handbooks, manuals, etc\.|Outlines, syllabi, etc\.|Textbooks|'
                 r'Study and teaching|Problems, exercises, etc\.|Examinations|'
                 r'Questions and answers|Bibliography|Bibliographies|Catalogs|Indexes|'
                 r'Abstracts|Reviews|Book reviews|Almanacs|Yearbooks|Directories|'
                 r'Gazetteers|Atlases|Maps|Statistics|Tables|Formulae|Chronologies|'
                 r'Timelines)\b', t, re.I):
        return "Reference / Encyclopedias / Dictionaries / Bibliographies"

    if re.search(r'\b(Folklore|Folk literature|Fairy tales|Fables|Legends?|Myths?|Mythology|'
                 r'Mythological|Mythological character|Giants?|Dwarfs?|Elves|Goblins?|Trolls?|'
                 r'Ogres?|Monsters?|Dragons?|Unicorns?|Mermaids?|Sea monsters|Heroes|'
                 r'Heroes and heroines|Heroic|Epics?|Sagas?|Eddas?|Norse mythology|'
                 r'Greek mythology|Roman mythology|Egyptian mythology|Celtic mythology|'
                 r'Hindu mythology|Buddhist mythology|Native American mythology|Tall tales)\b',
                 t, re.I):
        return "Folklore / Mythology / Fairy Tales"

    if re.search(r'\b(Games|Board games|Card games|Chess|Puzzles?|Crosswords?|Sudoku|'
                 r'Role-playing games|Dungeons and Dragons|Video games|Computer games|Crafts|'
                 r'Handicraft|Woodwork|Woodworking|Metalwork|Pottery|Ceramics|Glass|'
                 r'Leatherwork|Bookbinding|Calligraphy|Origami|Scrapbooking|Knitting|Crochet|'
                 r'Sewing|Quilting|Embroidery|Needlework|Weaving|Basket making|'
                 r'Jewelry making|Toy making|Dollmaking|Model making|Hobbies|'
                 r'Collectors and collecting|Coins|Stamps|Antiques|Antique dealers|'
                 r'Art -- Collectors and collecting)\b', t, re.I):
        return "Games / Hobbies / Crafts / DIY"

    if re.search(r'\b(Education|Teaching|Teachers?|Schools?|Students?|Universities|'
                 r'Colleges?|College|Higher education|Adult education|Distance education|'
                 r'Home schooling|Curriculum|Curricula|Examinations|Tests|Study skills|'
                 r'Learning|Pedagogy|Educational psychology|Educational sociology|'
                 r'Education -- Philosophy|Education -- History)\b', t, re.I):
        return "Education / Teaching / Schools"

    if re.search(r'\b(Family|Families|Family life|Marriage|Married people|Husbands?|Wives|'
                 r'Parents?|Parenting|Fathers?|Mothers?|Children|Child care|Child development|'
                 r'Child rearing|Child psychology|Adolescence|Teenagers?|Youth|Aging|'
                 r'Older people|Elderly|Grandparents?|Siblings?|Brothers and sisters|'
                 r'Cousins?|Aunts?|Uncles?|Nieces?|Nephews?|In-laws|Divorce|Separation|'
                 r'Adoption|Stepfamilies|Single parents?|Widows?|Widowers?|Orphans?)\b',
                 t, re.I):
        return "Parenting / Family / Relationships"

    if re.search(r'\b(Animals?|Animal behavior|Animal intelligence|Animal welfare|'
                 r'Animal rights|Animal experimentation|Pets?|Dogs?|Cats?|Birds?|Horses?|'
                 r'Fish|Reptiles?|Amphibians?|Insects?|Spiders?|Wildlife|Zoo animals|'
                 r'Domestic animals|Farm animals|Livestock|Wildlife conservation|'
                 r'Endangered species|Extinct animals|Extinct birds|Animal sanctuaries|'
                 r'Veterinary medicine|Zoology|Entomology|Ornithology|Marine biology|'
                 r'Birds -- Behavior|Birds -- Nests)\b', t, re.I):
        return "Animals / Pets / Nature Writing"

    if re.search(r'\b(African American|African American Literature|African American Romance|'
                 r'Black Literature|Black people|Black race|Black nationalism|'
                 r'Harlem Renaissance|Slavery|Civil Rights|Asian American|Chinese Americans|'
                 r'Japanese Americans|Korean Americans|Indian Americans|Arab Americans|'
                 r'Hispanic Americans|Latino|Mexican Americans|Native Americans|'
                 r'Indians of North America|Aboriginal Australians|Maori|Pacific Islanders|'
                 r'Jewish|Judaism|Jews|Holocaust|Zionism|Israel|Palestine|Irish|Scottish|'
                 r'Welsh|English|British|Canadian|Australian|New Zealand|South African|'
                 r'Indian|Pakistani|Bangladeshi|Sri Lankan|Chinese|Japanese|Korean|'
                 r'Vietnamese|Thai|Indonesian|Filipino|Malaysian|Singaporean|'
                 r'Middle Eastern|African|Caribbean|Latin American|South American|'
                 r'European)\b', t, re.I):
        return "Regional / Cultural Studies"

    if re.search(r'\b(Journalism|Journalists?|Newspapers?|Periodicals?|Magazines?|'
                 r'Broadcasting|Radio|Television|Media|Mass media|Press|Publishing|'
                 r'Book industries and trade|Booksellers and bookselling|Bookbinding|'
                 r'Book collecting|Books and reading|Libraries|Library science|Archives|'
                 r'Manuscripts|Rare books)\b', t, re.I):
        return "Media / Journalism / Publishing / Books"

    if re.search(r'\b(Computers?|Computer Science|Computer programming|Computer networks|'
                 r'Computer security|Computer hackers?|Computer crimes?|Software|Hardware|'
                 r'Internet|World Wide Web|Web development|Databases?|Data science|'
                 r'Artificial Intelligence|Machine learning|Robotics|Automation|'
                 r'Information technology|IT|Digital|Cyber)\b', t, re.I):
        return "Computing / Internet / Information Technology"

    if re.search(r'\b(Transportation|Traffic|Roads?|Highways?|Bridges?|Tunnels?|Canals?|'
                 r'Railroads?|Railways?|Trains?|Subways?|Trams?|Buses?|Automobiles?|Cars?|'
                 r'Motorcycles?|Bicycles?|Cycling|Ships?|Boats?|Ports?|Harbors?|Airports?|'
                 r'Airlines?|Aviation|Spaceports?|City planning|Urban planning|Urban renewal|'
                 r'Housing|Public works|Utilities|Water supply|Sewerage|Waste management|'
                 r'Sanitation)\b', t, re.I):
        return "Transportation / Infrastructure / Urban Studies"

    # return "General / Misc / Unclassified"

    # ---------- 25. Law / Government / Public Administration ----------
    if re.search(r'\b(Law|Legal|Courts?|Judges?|Lawyers?|Trials?|'
                 r'Trials, litigation, etc\.|Criminal law|Civil law|'
                 r'Constitutional law|International law|Maritime law|Military law|'
                 r'Government|Politics|Public administration|Administrative agencies|'
                 r'Civil service|Diplomacy|Diplomats?|Foreign relations|Embassies|'
                 r'Treaties?|Citizenship|Immigration|Emigration and immigration|'
                 r'Naturalization|Aliens|Refugees?|Police|Law enforcement|Prisons?|'
                 r'Punishment|Death penalty|Capital punishment)\b', t, re.I):
        return "Law / Government / Public Administration"

    # ---------- 26. Business / Economics / Finance ----------
    if re.search(r'\b(Business|Businesspeople|Businessmen|Businesswomen|'
                 r'Entrepreneurship|Commerce|Trade|Industry|Industries|'
                 r'Manufacturing|Factories|Factory system|Management|Marketing|'
                 r'Advertising|Sales|Retail|Department stores|Economics|Economic|'
                 r'Finance|Banking|Banks and banking|Money|Currency|Investments|'
                 r'Stocks|Bonds|Real estate|Insurance|Accounting|Bookkeeping|'
                 r'Budget|Taxation|Tariff|Labor|Wages|Working class|Labor unions|'
                 r'Strikes|Unemployment|Capitalism|Socialism|Communism|'
                 r'Mercantilism|Physiocracy)\b', t, re.I):
        return "Business / Economics / Finance"

    # ---------- 27. Technology / Engineering / Agriculture ----------
    if re.search(r'\b(Technology|Engineering|Civil engineering|'
                 r'Mechanical engineering|Electrical engineering|'
                 r'Chemical engineering|Industrial arts|Manufacturing|Machinery|'
                 r'Tools|Inventions?|Inventors?|Patents?|Agriculture|Farming|'
                 r'Farm life|Farmers?|Crops?|Livestock|Cattle|Sheep|Poultry|'
                 r'Horses|Dogs|Beekeeping|Bee culture|Aquaculture|Fishing|'
                 r'Forestry|Horticulture|Mining|Mines and mining|Coal mines and mining|'
                 r'Gold mines and mining|Silver mines and mining|'
                 r'Copper mines and mining|Iron mines and mining|Quarries|'
                 r'Petroleum|Oil|Gas|Construction|Building|Architecture|'
                 r'Carpentry|Masonry|Plumbing|Electricity)\b', t, re.I):
        return "Technology / Engineering / Agriculture"

    # ---------- 28. Medicine / Health / Body ----------
    if re.search(r'\b(Medicine|Medical|Health|Diseases?|Illness|Sick|Patients?|'
                 r'Hospitals?|Nurses?|Nursing|Doctors?|Physicians?|Surgeons?|'
                 r'Surgery|Dentistry|Dentists?|Pharmacology|Pharmacy|Drugs?|'
                 r'Drug abuse|Drug addicts?|Alcoholism|Alcoholics?|Smoking|Tobacco|'
                 r'Anatomy|Physiology|Human body|Body|Brain|Heart|Blood|Nutrition|'
                 r'Diet|Diet in disease|Exercise|Physical fitness|Yoga|Massage|'
                 r'Alternative medicine|Herbs -- Therapeutic use|Homeopathy|'
                 r'Chiropractic|Mental health|Psychiatry|Psychology|Depression|'
                 r'Anxiety|Stress|Trauma|Grief|Death|Dying|Bereavement|Suicide|'
                 r'Naturopathy|Insulin|Diabetes|Obesity|Hygiene|Sanitation|'
                 r'Embryology|Materia medica|Medicinal plants|Ginseng)\b', t, re.I):
        return "Medicine / Health / Body"

    # ---------- 29. Reference ----------
    if re.search(r'\b(Reference|Encyclopedias and dictionaries|Dictionaries|'
                 r'Encyclopedias|Handbooks, manuals, etc\.|Outlines, syllabi, etc\.|'
                 r'Textbooks|Study and teaching|Problems, exercises, etc\.|'
                 r'Examinations|Questions and answers|Bibliography|Bibliographies|'
                 r'Catalogs|Indexes|Abstracts|Reviews|Book reviews|Almanacs|'
                 r'Yearbooks|Directories|Gazetteers|Atlases|Maps|Statistics|Tables|'
                 r'Formulae|Chronologies|Timelines|Quotations|Knots and splices|'
                 r'Calendars)\b', t, re.I):
        return "Reference / Encyclopedias / Dictionaries / Bibliographies"

    # ---------- 30. Folklore / Mythology / Fairy Tales ----------
    if re.search(r'\b(Folklore|Folk literature|Fairy tales|Fables|Legends?|Myths?|'
                 r'Mythology|Mythological|Mythological character|Giants?|Dwarfs?|'
                 r'Elves|Goblins?|Trolls?|Ogres?|Monsters?|Dragons?|Unicorns?|'
                 r'Mermaids?|Sea monsters|Heroes|Heroes and heroines|Heroic|Epics?|'
                 r'Sagas?|Eddas?|Norse mythology|Greek mythology|Roman mythology|'
                 r'Egyptian mythology|Celtic mythology|Hindu mythology|'
                 r'Buddhist mythology|Native American mythology|Tall tales|Gods)\b',
                 t, re.I):
        return "Folklore / Mythology / Fairy Tales"

    # ---------- 31. Games / Hobbies / Crafts / DIY ----------
    if re.search(r'\b(Games|Board games|Card games|Chess|Puzzles?|Crosswords?|'
                 r'Sudoku|Role-playing games|Dungeons and Dragons|Video games|'
                 r'Computer games|Crafts|Handicraft|Woodwork|Woodworking|Metalwork|'
                 r'Pottery|Ceramics|Glass|Leatherwork|Bookbinding|Calligraphy|'
                 r'Origami|Scrapbooking|Knitting|Crochet|Sewing|Quilting|Embroidery|'
                 r'Needlework|Weaving|Basket making|Jewelry making|Toy making|'
                 r'Dollmaking|Model making|Hobbies|Collectors and collecting|Coins|'
                 r'Stamps|Antiques|Antique dealers|Art -- Collectors and collecting)\b',
                 t, re.I):
        return "Games / Hobbies / Crafts / DIY"

    # ---------- 32. Education ----------
    if re.search(r'\b(Education|Teaching|Teachers?|Schools?|Students?|Universities|'
                 r'Colleges?|College|Higher education|Adult education|'
                 r'Distance education|Home schooling|Curriculum|Curricula|'
                 r'Examinations|Tests|Study skills|Learning|Pedagogy|'
                 r'Educational psychology|Educational sociology|'
                 r'Education -- Philosophy|Education -- History)\b', t, re.I):
        return "Education / Teaching / Schools"

    # ---------- 33. Parenting / Family / Relationships ----------
    if re.search(r'\b(Family|Families|Family life|Marriage|Married people|Husbands?|'
                 r'Wives|Parents?|Parenting|Fathers?|Mothers?|Children|Child care|'
                 r'Child development|Child rearing|Child psychology|Adolescence|'
                 r'Teenagers?|Youth|Aging|Older people|Elderly|Grandparents?|'
                 r'Siblings?|Brothers and sisters|Cousins?|Aunts?|Uncles?|Nieces?|'
                 r'Nephews?|In-laws|Divorce|Separation|Adoption|Stepfamilies|'
                 r'Single parents?|Widows?|Widowers?|Orphans?)\b', t, re.I):
        return "Parenting / Family / Relationships"

    # ---------- 34. Animals / Pets / Nature Writing ----------
    if re.search(r'\b(Animals?|Animal behavior|Animal intelligence|Animal welfare|'
                 r'Animal rights|Animal experimentation|Pets?|Dogs?|Cats?|Birds?|'
                 r'Horses?|Fish|Reptiles?|Amphibians?|Insects?|Spiders?|Wildlife|'
                 r'Zoo animals|Domestic animals|Farm animals|Livestock|'
                 r'Wildlife conservation|Endangered species|Extinct animals|'
                 r'Extinct birds|Animal sanctuaries|Veterinary medicine|Zoology|'
                 r'Entomology|Ornithology|Marine biology|Birds -- Behavior|'
                 r'Birds -- Nests)\b', t, re.I):
        return "Animals / Pets / Nature Writing"

    # ---------- 35. Regional / Cultural Studies ----------
    if re.search(r'\b(African American|African American Literature|'
                 r'African American Romance|Black Literature|Black people|'
                 r'Black race|Black nationalism|Harlem Renaissance|Slavery|'
                 r'Civil Rights|Asian American|Chinese Americans|Japanese Americans|'
                 r'Korean Americans|Indian Americans|Arab Americans|'
                 r'Hispanic Americans|Latino|Mexican Americans|Native Americans|'
                 r'Indians of North America|Aboriginal Australians|Maori|'
                 r'Pacific Islanders|Jewish|Judaism|Jews|Holocaust|Zionism|Israel|'
                 r'Palestine|Irish|Scottish|Welsh|English|British|Canadian|'
                 r'Australian|New Zealand|South African|Indian|Pakistani|'
                 r'Bangladeshi|Sri Lankan|Chinese|Japanese|Korean|Vietnamese|Thai|'
                 r'Indonesian|Filipino|Malaysian|Singaporean|Middle Eastern|'
                 r'African|Caribbean|Latin American|South American|European)\b',
                 t, re.I):
        return "Regional / Cultural Studies"

    # ---------- 36. Media / Journalism / Publishing / Books ----------
    if re.search(r'\b(Journalism|Journalists?|Newspapers?|Periodicals?|Magazines?|'
                 r'Broadcasting|Radio|Television|Media|Mass media|Press|Publishing|'
                 r'Book industries and trade|Booksellers and bookselling|Bookbinding|'
                 r'Book collecting|Books and reading|Libraries|Library science|'
                 r'Archives|Manuscripts|Rare books|Audiobook|Media Tie In)\b',
                 t, re.I):
        return "Media / Journalism / Publishing / Books"

    # ---------- 37. Computing ----------
    if re.search(r'\b(Computers?|Computer Science|Computer programming|'
                 r'Computer networks|Computer security|Computer hackers?|'
                 r'Computer crimes?|Software|Hardware|Internet|World Wide Web|'
                 r'Web development|Databases?|Data science|Artificial Intelligence|'
                 r'Machine learning|Robotics|Automation|Information technology|IT|'
                 r'Digital|Cyber)\b', t, re.I):
        return "Computing / Internet / Information Technology"

    return "General / Misc / Unclassified"