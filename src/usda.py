"""Phase 2. Integration: map ingredient phrases to USDA SR Legacy foods (values per 100 g)."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import RAW
from .text import singular, tokens

NUTRIENTS = {1008: "kcal", 1003: "protein", 1004: "fat", 1005: "carb", 1258: "satfat", 2000: "sugar", 1093: "sodium"}
FEATURES = [f"usda_{v}" for v in NUTRIENTS.values()]
# Everyday names that SR Legacy words differently. Checked by hand against the food list.
ALIAS = {
    "butter": "Butter, salted", "unsalted butter": "Butter, without salt", "egg": "Egg, whole, raw, fresh",
    "sugar": "Sugars, granulated", "white sugar": "Sugars, granulated", "granulated sugar": "Sugars, granulated",
    "caster sugar": "Sugars, granulated", "brown sugar": "Sugars, brown", "light brown sugar": "Sugars, brown",
    "dark brown sugar": "Sugars, brown", "powdered sugar": "Sugars, powdered", "icing sugar": "Sugars, powdered",
    "confectioner sugar": "Sugars, powdered", "salt": "Salt, table", "kosher salt": "Salt, table",
    "sea salt": "Salt, table", "olive oil": "Oil, olive, salad or cooking",
    "virgin olive oil": "Oil, olive, salad or cooking", "vegetable oil": "Oil, soybean, salad or cooking",
    "oil": "Oil, soybean, salad or cooking", "canola oil": "Oil, canola",
    "flour": "Wheat flour, white, all-purpose, enriched, bleached",
    "all purpose flour": "Wheat flour, white, all-purpose, enriched, bleached",
    "plain flour": "Wheat flour, white, all-purpose, enriched, bleached",
    "milk": "Milk, whole, 3.25% milkfat, with added vitamin D",
    "whole milk": "Milk, whole, 3.25% milkfat, with added vitamin D", "pepper": "Spices, pepper, black",
    "black pepper": "Spices, pepper, black", "ground black pepper": "Spices, pepper, black",
    "ground pepper": "Spices, pepper, black", "garlic": "Garlic, raw", "garlic clove": "Garlic, raw",
    "onion": "Onions, raw", "water": "Beverages, water, tap, drinking", "tomato": "Tomatoes, red, ripe, raw, year round average",
    "potato": "Potatoes, flesh and skin, raw", "carrot": "Carrots, raw", "celery": "Celery, raw",
    "lemon juice": "Lemon juice, raw", "chicken breast": "Chicken, broiler or fryers, breast, skinless, boneless, meat only, raw",
    "chicken": "Chicken, broilers or fryers, meat and skin, raw", "cream": "Cream, fluid, heavy whipping",
    "heavy cream": "Cream, fluid, heavy whipping", "whipping cream": "Cream, fluid, heavy whipping",
    "sour cream": "Cream, sour, cultured", "cinnamon": "Spices, cinnamon, ground", "honey": "Honey",
    "vanilla": "Vanilla extract", "cornstarch": "Cornstarch", "mayonnaise": "Salad dressing, mayonnaise, regular",
    "ground beef": "Beef, ground, 80% lean meat / 20% fat, raw", "shrimp": "Crustaceans, shrimp, raw",
    "rice": "Rice, white, long-grain, regular, raw, enriched", "cheese": "Cheese, cheddar (Includes foods for USDA's Food Distribution Program)",
    "parmesan cheese": "Cheese, parmesan, grated", "cheddar cheese": "Cheese, cheddar (Includes foods for USDA's Food Distribution Program)", "bacon": "Pork, cured, bacon, unprepared",
    "margarine": "Margarine, regular, 80% fat, composite, stick, with salt", "walnut": "Nuts, walnuts, english",
    "pecan": "Nuts, pecans", "almond": "Nuts, almonds",
    "soy sauce": "Soy sauce made from soy and wheat (shoyu)", "light soy sauce": "Soy sauce made from soy and wheat (shoyu)",
    "chicken broth": "Soup, chicken broth, ready-to-serve", "beef broth": "Soup, beef broth or bouillon canned, ready-to-serve",
    "vegetable broth": "Soup, vegetable broth, ready to serve", "vegetable stock": "Soup, vegetable broth, ready to serve",
    "buttermilk": "Milk, buttermilk, fluid, cultured, reduced fat", "skim milk": "Milk, nonfat, fluid",
    "nonfat milk": "Milk, nonfat, fluid", "low fat milk": "Milk, lowfat, fluid, 1% milkfat",
    "red pepper flake": "Spices, pepper, red or cayenne", "red bell pepper": "Peppers, sweet, red, raw",
    "green bell pepper": "Peppers, sweet, green, raw", "bell pepper": "Peppers, sweet, green, raw",
    "yellow bell pepper": "Peppers, sweet, yellow, raw", "monterey jack cheese": "Cheese, monterey",
    "mozzarella cheese": "Cheese, mozzarella, whole milk", "boiling water": "Beverages, water, tap, drinking",
    "cold water": "Beverages, water, tap, drinking", "warm water": "Beverages, water, tap, drinking",
    "hot water": "Beverages, water, tap, drinking", "ice": "Beverages, water, tap, drinking",
    "ice cube": "Beverages, water, tap, drinking", "semi sweet chocolate chip": "Candies, semisweet chocolate",
    "chocolate chip": "Candies, semisweet chocolate", "semisweet chocolate": "Candies, semisweet chocolate",
    "nut": "Nuts, mixed nuts", "sesame seed": "Seeds, sesame seeds, whole", "bread": "Bread, white, commercially prepared",
    "white bread": "Bread, white, commercially prepared", "cinnamon stick": "Spices, cinnamon, ground",
    "mint": "Peppermint, fresh", "mint leaf": "Peppermint, fresh", "cocoa": "Cocoa, dry powder, unsweetened",
    "cherry tomato": "Tomatoes, red, ripe, raw, year round average", "plum tomato": "Tomatoes, red, ripe, raw, year round average",
    "roma tomato": "Tomatoes, red, ripe, raw, year round average", "tomato sauce": "Tomato products, canned, sauce",
    "dry red wine": "Alcoholic beverage, wine, table, red", "red wine": "Alcoholic beverage, wine, table, red",
    "chicken thigh": "Chicken, broilers or fryers, thigh, meat and skin, raw", "yeast": "Leavening agents, yeast, baker's, active dry",
    "lemon zest": "Lemon peel, raw", "lemon rind": "Lemon peel, raw", "orange zest": "Orange peel, raw",
    "orange rind": "Orange peel, raw", "corn tortilla": "Tortillas, ready-to-bake or -fry, corn",
    "salmon fillet": "Fish, salmon, Atlantic, farmed, raw", "yogurt": "Yogurt, plain, whole milk",
    "plain yogurt": "Yogurt, plain, whole milk", "pork chop": "Pork, fresh, loin, whole, separable lean and fat, raw",
    "cool whip": "Dessert topping, powdered", "sage": "Spices, sage, ground", "cornmeal": "Cornmeal, degermed, enriched, yellow",
    "coconut milk": "Nuts, coconut milk, canned", "mushroom": "Mushrooms, white, raw", "button mushroom": "Mushrooms, white, raw",
    "self raising flour": "Wheat flour, white, all-purpose, self-rising, enriched", "peanut oil": "Oil, peanut, salad or cooking",
    "ground coriander": "Spices, coriander seed", "sherry wine": "Alcoholic beverage, wine, dessert, dry",
    "graham cracker crumb": "Cookies, graham crackers, plain or honey", "egg white": "Egg, white, raw, fresh",
}
# Cuts and shapes that do not change which food it is.
TRIM = set("rib half leaf flake piece fillet floret stalk sprig wedge chunk crumb cube heart strip kernel spear top".split())
AVOID = set("""babyfood infant fast restaurant snack candy kraft pillsbury campbell usda commodity formula imitation
dehydrated dried powder leaf native alaska baby denny applebee kfc mcdonald""".split())


def load_foods():
    food = pd.read_csv(RAW / "food.csv", usecols=["fdc_id", "description"])
    fn = pd.read_csv(RAW / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    fn = fn[fn["nutrient_id"].isin(NUTRIENTS)]
    wide = fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount").rename(columns=NUTRIENTS)
    return food.merge(wide.fillna(0.0).reset_index(), on="fdc_id").reset_index(drop=True)


class Matcher:
    """All words of the phrase must appear in the description; short, raw, head-first entries win."""

    def __init__(self, foods):
        names = foods["description"].tolist()
        exact = {d: i for i, d in enumerate(names)}
        self.alias = {}
        for phrase, target in ALIAS.items():             # exact name, else the shortest name starting with it
            hits = [i for i, d in enumerate(names) if d.startswith(target)]
            if not hits:
                raise KeyError(f"alias not in SR Legacy: {phrase} -> {target}")
            self.alias[phrase] = exact.get(target, min(hits, key=lambda i: len(names[i])))
        self.tok = [[singular(t) for t in tokens(d)] for d in foods["description"]]
        self.head = [{singular(t) for t in tokens(d.split(",")[0])} for d in foods["description"]]
        self.index = defaultdict(set)
        for i, ts in enumerate(self.tok):
            for t in ts:
                self.index[t].add(i)

    def _best(self, words):
        cand = set.intersection(*(self.index.get(w, set()) for w in words)) if words else set()
        if not cand:
            return None
        ws = set(words)

        def score(i):
            ts = set(self.tok[i])
            return (2.0 * (words[-1] in self.head[i]) + 1.0 * (self.head[i] <= ws) + 0.5 * ("raw" in ts)
                    - 2.0 * bool((ts & AVOID) - ws) - 0.15 * len(ts - ws), -i)
        return max(cand, key=score)

    def match(self, phrase):
        """Row index and match level: alias, full phrase, or the shortened phrase that keeps the head noun."""
        if phrase in self.alias:
            return self.alias[phrase], "alias"
        words = phrase.split()
        while len(words) > 1 and words[-1] in TRIM:
            words = words[:-1]
        for cut in range(len(words)):
            if " ".join(words[cut:]) in self.alias:
                return self.alias[" ".join(words[cut:])], "alias" if cut == 0 else "shortened"
            i = self._best(words[cut:])
            if i is not None:
                return i, "full" if cut == 0 else "shortened"
        return None, "none"


def recipe_features(ingredient_lists, table):
    """Mean nutrient density of the matched ingredients. Quantities are not in the data, so every
    ingredient weighs the same. Rows without a match get NaN and are imputed with the training mean."""
    values = {p: v for p, v in zip(table.index, table[list(NUTRIENTS.values())].to_numpy())}
    out = np.full((len(ingredient_lists), len(NUTRIENTS)), np.nan)
    cover = np.zeros(len(ingredient_lists))
    for r, ing in enumerate(ingredient_lists):
        hit = [values[p] for p in ing if p in values]
        cover[r] = len(hit) / len(ing)
        if hit:
            out[r] = np.mean(hit, axis=0)
    return out, cover
