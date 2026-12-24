"""Rule-based diet label from ingredient phrases.

Every phrase gets one verdict: meat, animal (dairy, egg, honey), unsure, or plant.
The lexicon was written from training rows only and is frozen before phase 10.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

MEAT = set("""beef steak veal pork ham bacon sausage chorizo prosciutto pancetta salami pepperoni lamb mutton
goat venison rabbit bison chicken turkey duck goose hen quail poultry meat meatball hamburger burger brisket
sirloin ribeye chuck tenderloin rib sparerib bratwurst kielbasa hotdog frankfurter wiener bologna pastrami
salmon tuna cod halibut tilapia trout snapper catfish sole flounder haddock mackerel sardine anchovy bass
swordfish mahi grouper fish shrimp prawn crab crabmeat lobster clam mussel oyster scallop squid calamari
octopus seafood caviar roe crawfish lard suet liver giblet oxtail foie ground_round linguica andouille
crayfish eel monkfish perch pheasant roughy spam roast liverwurst tripe drumstick capicola mortadella surimi""".split())
ANIMAL = set("""milk butter cheese cream egg yogurt yoghurt buttermilk ghee honey whey custard parmesan
mozzarella cheddar feta ricotta mascarpone brie gouda gruyere provolone romano asiago camembert gorgonzola
velveeta parmigiano reggiano pecorino havarti fontina monterey jack colby stilton roquefort neufchatel
mayonnaise mayo miracle meringue gelatin gelatine jello marshmallow queso paneer kefir creme fraiche half
eggnog curd manchego muenster edam emmenthaler boursin yolk nougat ghirardelli""".split())
UNSURE = set("""broth stock bouillon worcestershire margarine chocolate bread mix pastry dough crust cake
cookie brownie cracker biscuit croissant pie pesto dressing gravy soup sauce noodle pasta ravioli tortellini
caramel fudge whip whipping topping shortening tortilla roll bun crouton stuffing cooky wafer oreo bisquick
pudding candy granola naan brioche muffin bagel phyllo filo wonton icing frosting ladyfinger toffee
butterscotch pizza lasagna gnocchi""".split())
# Phrases whose words look animal but are plants, and the reverse.
PLANT_PHRASES = ["celery rib", "rib celery", "cream tartar", "cream coconut", "pecan half", "walnut half", "soya milk",
                 "soy mayonnaise", "soy cream cheese", "soy mozzarella cheese", "soy sausage", "soy chorizo", "soy",
                 "soya", "tempeh", "non dairy", "coconut butter", "coconut meat", "creme de cacao", "creme de menthe",
                 "creme de cassis", "evaporated cane", "vegenaise", "coleslaw mix", "taco seasoning mix",
                 "bread machine yeast", "roast garlic", "ener g egg", "earth balance", "nayonaise", "chili seasoning mix",
                 "coconut milk", "coconut cream", "cream of coconut", "almond milk", "soy milk", "soymilk", "rice milk",
                 "oat milk", "cashew milk", "peanut butter", "almond butter", "cashew butter", "nut butter",
                 "apple butter", "cocoa butter", "sunflower butter", "butter bean", "butter lettuce", "butterhead",
                 "cream of tartar", "cream corn", "cream style corn", "vegan", "tofu", "vegetarian", "veggie",
                 "soy cheese", "soy yogurt", "oyster mushroom", "goat weed", "hen of the wood", "clamshell",
                 "egg replacer", "egg substitute vegan", "beefsteak tomato", "beef tomato", "steak seasoning",
                 "poultry seasoning", "steak spice", "old bay", "crab boil", "seafood seasoning", "meat substitute",
                 "meatless", "vegetable broth", "vegetable stock", "vegetable bouillon", "soy sauce", "tomato sauce",
                 "hot sauce", "tabasco", "pepper sauce", "chili sauce", "barbecue sauce", "bbq sauce", "applesauce",
                 "cranberry sauce", "hoisin", "teriyaki sauce", "tamari", "corn tortilla", "nondairy", "dairy free",
                 "vegetable shortening", "chicken seasoning", "fish seasoning", "half lemon", "textured", "milkweed",
                 "ice cream salt", "taco sauce", "enchilada sauce", "cocktail sauce", "marinara sauce", "plum sauce",
                 "steak sauce", "milk thistle", "rice noodle", "bread flour", "cake flour", "pastry flour",
                 "pie filling", "cooking spray", "pumpkin pie spice", "apple pie spice"]
ANIMAL_PHRASES = ["egg noodle", "whipped topping", "cool whip", "milk chocolate", "ice cream", "sweetened condensed",
                  "evaporated", "alfredo", "tzatziki", "cream cheese", "half and half", "ranch dressing",
                  "caesar dressing", "hollandaise", "bearnaise", "dulce de leche"]
MEAT_PHRASES = ["fish sauce", "oyster sauce", "shrimp paste", "ground round", "ground chuck", "hot dog", "cold cut",
                "cream of chicken", "clam juice", "bacon bit", "beef broth", "chicken broth", "round roast",
                "mince", "boston butt", "tri tip", "london broil", "cornish", "spare rib", "deli roast"]
# Bread sold under a meat dish name: the meat itself is listed separately when it is used.
UNSURE_PHRASES = ["hamburger bun", "hot dog bun", "hamburger roll", "hot dog roll", "steak roll", "mock turtle"]


def _has(phrase, items):
    padded = f" {phrase} "
    return any(f" {p} " in padded for p in items)


@lru_cache(maxsize=None)
def verdict(phrase):
    words = set(phrase.split())
    if _has(phrase, UNSURE_PHRASES):
        return "unsure"
    if _has(phrase, ["goat cheese", "goat milk", "goat yogurt"]):
        return "animal"
    if _has(phrase, PLANT_PHRASES):              # first, so "vegan chicken broth" is a plant
        return "plant"
    if _has(phrase, MEAT_PHRASES):
        return "meat"
    if "mincemeat" in words or (words & {"flavor", "flavored", "flavoring", "flavour"} and words & MEAT):
        return "unsure"
    if words & MEAT:
        return "meat"
    if _has(phrase, ANIMAL_PHRASES) or words & ANIMAL:
        return "animal"
    if words & UNSURE:
        return "unsure"
    return "plant"


def counts(ingredients):
    """(meat, animal, unsure) counts of one recipe."""
    v = [verdict(p) for p in ingredients]
    return v.count("meat"), v.count("animal"), v.count("unsure")


def rule_label(ingredients):
    m, a, _ = counts(ingredients)
    return "meat" if m else "vegetarian" if a else "vegan"


def lexicon_hash():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
