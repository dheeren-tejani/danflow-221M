#!/usr/bin/env python3
"""
Semantically Coherent, Diverse Tag-Based Prompt Generator for Danbooru-style Vocabularies.

Features:
- Loads and strictly validates all emitted tags against `tag_vocab.json`.
- Filters meta/noise/error tags and blocks harmful/underage/non-consensual/gore tags.
- Supports SFW, Suggestive (ecchi/swimwear/lingerie), and Adult NSFW modes.
- Enforces semantic coherence across subject, framing, anatomy, palette-matched outfits,
  poses, expressions, environments, lighting, and art styles.
- Dynamically mines `tag_vocab.json` for color variants, props, and details for high diversity.
- Tunable prompt length (default: 30-40 tags) and optional token ID output.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Safety & Meta/Noise Filters
# ---------------------------------------------------------------------------

BLOCKED_SUBSTRINGS = (
    # Special tokens
    "__pad__", "__null__",
    # Underage / minor-related
    "loli", "shota", "child", "baby", "toddler", "kindergarten", "aged_down",
    "age_regression", "elementary_school", "middle_school", "minigirl", "miniboy",
    "mesugaki", "onee-loli", "onee-shota", "onii-shota", "daughter", "son",
    "siblings", "brother", "sister", "incest", "twincest", "family", "mother_and",
    "father_and", "cousins", "diaper", "pacifier",
    # Non-consensual / violence / gore / self-harm / extreme
    "rape", "molest", "chikan", "unconscious", "drugged", "forced_", "abuse",
    "torture", "guro", "corpse", "decapitat", "severed_", "intestines", "suicide",
    "self-harm", "noose", "strangling", "asphyxiation", "impaled", "ryona",
    "bestiality", "pokephilia", "animal_penis", "horse_penis", "dog_penis",
    "knotted_penis", "pee", "urinal", "toilet", "vore", "spank", "whip_marks",
    "slap_mark", "bruise", "blood", "bleeding", "injury", "scratches", "stab",
    "swastika", "tentacle_sex", "tentacle_pit", "tentacles_under", "tentacles_on",
    "non-consensual", "slave", "humiliation", "bullying", "netorare", "cheating_",
    "prostitution", "public_use", "mind_control", "hypno", "drugs", "death",
    "dead", "grave", "coffin", "gun_to_head", "crying_with_eyes_open",
    "pregnant", "impregnation", "fertilization", "defloration", "amputee",
    "missing_limb", "disembodied", "stitched_", "deformed", "ugly_man", "fat_man",
)

META_AND_NOISE_EXACT = {
    "signature", "artist_name", "character_name", "copyright_name", "copyright_notice",
    "company_name", "group_name", "circle_name", "twitter_username", "patreon_username",
    "weibo_username", "pixiv_id", "pixiv_username", "fanbox_username", "deviantart_username",
    "instagram_username", "facebook_username", "gumroad_username", "tumblr_username",
    "twitter_logo", "patreon_logo", "weibo_logo", "pixiv_logo", "instagram_logo",
    "artist_logo", "watermark", "sample_watermark", "web_address", "qr_code", "barcode",
    "dated", "page_number", "cover", "cover_page", "doujin_cover", "magazine_cover",
    "novel_cover", "manga_cover", "dvd_cover", "album_cover", "fake_cover",
    "fake_magazine_cover", "fake_screenshot", "fake_phone_screenshot", "cover_image",
    "comic", "4koma", "2koma", "3koma", "1koma", "silent_comic", "multiple_4koma",
    "square_4koma", "segmented_comic", "left-to-right_manga", "sequential",
    "speech_bubble", "thought_bubble", "blank_speech_bubble", "dialogue_box", "chat_log",
    "english_text", "chinese_text", "korean_text", "romaji_text", "russian_text",
    "german_text", "french_text", "italian_text", "spanish_text", "thai_text",
    "simplified_chinese_text", "traditional_chinese_text", "mixed-language_text",
    "bilingual", "engrish_text", "colored_text", "censored_text", "text_focus",
    "wall_of_text", "subtitled", "furigana", "credits", "credits_page", "title",
    "title_parody", "content_rating", "timestamp", "stats", "chart", "height_chart",
    "expression_chart", "reference_sheet", "reference_inset", "character_profile",
    "turnaround", "color_guide", "multiple_views", "split_screen", "inset", "photo_inset",
    "chibi_inset", "projected_inset", "inset_border", "border", "white_border",
    "black_border", "red_border", "blue_border", "pink_border", "brown_border",
    "yellow_border", "grey_border", "outside_border", "letterboxed", "pillarboxed",
    "rounded_corners", "bad_anatomy", "bad_feet", "bad_perspective", "artistic_error",
    "wrong_foot", "wardrobe_error", "censored", "mosaic_censoring", "bar_censor",
    "convenient_censoring", "out-of-frame_censoring", "pointless_censoring",
    "light_censor", "steam_censor", "soap_censor", "heart_censor", "blur_censor",
    "blank_censor", "character_censor", "identity_censor", "transparent_censoring",
    "novelty_censor", "hair_censor", "tail_censor", "meme", "parody", "style_parody",
    "card_parody", "logo_parody", "fine_art_parody", "crossover", "multiple_crossover",
    "in-franchise_crossover", "voice_actor_connection", "name_connection",
    "company_connection", "color_connection", "trait_connection", "country_connection",
    "creator_connection", "season_connection", "power_connection", "hair_color_connection",
    "historical_name_connection", "borrowed_character", "borrowed_design",
    "one-hour_drawing_challenge", "multiple_drawing_challenge", "sailor_moon_redraw_challenge_\\(meme\\)",
    "twitter_strip_game_\\(meme\\)", "they_had_lots_of_sex_afterwards_\\(meme\\)",
    "before_and_after", "comparison", "variations", "countdown", "like_and_retweet",
    "shindan_maker", "ad", "product_placement", "merchandise", "box_art", "circle_cut",
    "oekaki", "tegaki", "pixelated", "how_to", "meta", "what", "yes", "39",
    "character_signature", "user_interface", "heads-up_display", "health_bar", "cursor",
    "battery_indicator", "viewfinder", "window_\\(computing\\)",
}

YEAR_RE = re.compile(r"^(19|20)\d{2}$")
EMOTICON_OR_SYMBOL_RE = re.compile(r"^[^a-z0-9]+$|^[:;><=|xXoO03^+._/\\()]+$")


# ---------------------------------------------------------------------------
# 2. Structured Semantic Knowledge Base (Validated Against Loaded Vocab)
# ---------------------------------------------------------------------------

COLORS = [
    "black", "white", "red", "blue", "pink", "purple", "green",
    "yellow", "orange", "brown", "grey", "aqua",
]

PALETTES = [
    ("black", "white", "red"),
    ("white", "blue", "gold"),
    ("black", "purple", "white"),
    ("white", "pink", "red"),
    ("brown", "white", "orange"),
    ("black", "red", "grey"),
    ("blue", "white", "aqua"),
    ("green", "white", "brown"),
    ("black", "grey", "blue"),
    ("pink", "white", "purple"),
    ("red", "black", "white"),
    ("yellow", "white", "blue"),
    ("purple", "black", "pink"),
    ("white", "grey", "black"),
]

HAIR_LENGTHS = {
    "female": ["short_hair", "medium_hair", "long_hair", "very_long_hair", "absurdly_long_hair"],
    "male": ["very_short_hair", "short_hair", "medium_hair", "long_hair"],
}

HAIR_COLORS = [
    "black_hair", "blonde_hair", "brown_hair", "blue_hair", "white_hair",
    "pink_hair", "purple_hair", "grey_hair", "red_hair", "green_hair",
    "orange_hair", "aqua_hair", "light_brown_hair", "light_blue_hair", "dark_blue_hair",
]

HAIR_COLOR_MODIFIERS = [
    "multicolored_hair", "two-tone_hair", "gradient_hair", "streaked_hair",
    "colored_inner_hair", "colored_tips", "split-color_hair",
]

HAIR_STYLES = {
    "short": [
        "bob_cut", "inverted_bob", "messy_hair", "wavy_hair", "straight_hair",
        "spiked_hair", "sidecut", "undercut", "short_ponytail", "short_twintails",
        "curly_hair", "flipped_hair", "hair_slicked_back",
    ],
    "long": [
        "twintails", "low_twintails", "ponytail", "high_ponytail", "low_ponytail",
        "side_ponytail", "braid", "twin_braids", "single_braid", "side_braid",
        "french_braid", "braided_ponytail", "crown_braid", "hair_bun", "double_bun",
        "single_hair_bun", "braided_bun", "half_updo", "two_side_up", "one_side_up",
        "hime_cut", "drill_hair", "twin_drills", "wavy_hair", "straight_hair",
        "curly_hair", "messy_hair", "hair_down", "hair_over_shoulder", "low-tied_long_hair",
    ],
}

HAIR_BANGS_AND_DETAILS = [
    "blunt_bangs", "parted_bangs", "swept_bangs", "crossed_bangs", "asymmetrical_bangs",
    "diagonal_bangs", "long_bangs", "hair_between_eyes", "hair_over_one_eye",
    "sidelocks", "ahoge", "antenna_hair", "hair_intakes", "hair_behind_ear",
    "bangs_pinned_back", "curtained_hair", "blunt_ends", "floating_hair",
]

EYE_COLORS = [
    "blue_eyes", "red_eyes", "brown_eyes", "purple_eyes", "green_eyes",
    "yellow_eyes", "pink_eyes", "black_eyes", "grey_eyes", "aqua_eyes",
    "orange_eyes", "heterochromia", "multicolored_eyes", "gradient_eyes",
]

EYE_DETAILS = [
    "eyelashes", "long_eyelashes", "colored_eyelashes", "sparkling_eyes",
    "bright_pupils", "slit_pupils", "symbol-shaped_pupils", "star-shaped_pupils",
    "ringed_eyes", "tsurime", "tareme", "glowing_eyes", "eyeliner", "eyeshadow",
]

FACIAL_DETAILS = [
    "mole", "mole_under_eye", "mole_under_mouth", "freckles", "lipstick",
    "lipgloss", "makeup", "lips", "facial_mark", "glasses", "round_eyewear",
    "black-framed_eyewear", "semi-rimless_eyewear", "red-framed_eyewear",
]

# Expression clusters (mutually coherent mood -> tags)
EXPRESSION_CLUSTERS = {
    "happy": {
        "core": ["smile", "light_smile", "grin", "happy", "laughing"],
        "mouth": ["open_mouth", "closed_mouth", "teeth", "upper_teeth_only", "fang"],
        "extras": ["blush", "light_blush", "one_eye_closed", "sparkling_eyes", "nose_blush"],
    },
    "shy": {
        "core": ["blush", "embarrassed", "shy", "flustered", "nervous_smile"],
        "mouth": ["closed_mouth", "parted_lips", "wavy_mouth", "pout"],
        "extras": ["light_blush", "sweatdrop", "averting_eyes", "sideways_glance", "eyelashes"],
    },
    "cool": {
        "core": ["expressionless", "serious", "determined", "smirk", "light_smile"],
        "mouth": ["closed_mouth", "parted_lips"],
        "extras": ["half-closed_eyes", "narrowed_eyes", "tsurime", "glaring", "eyelashes"],
    },
    "playful": {
        "core": ["smug", "grin", "naughty_face", "evil_smile", "teasing"],
        "mouth": ["open_mouth", "tongue_out", "fang", "fangs", "licking_lips"],
        "extras": ["one_eye_closed", "blush", "raised_eyebrow", "v-shaped_eyebrows"],
    },
    "melancholic": {
        "core": ["sad", "frown", "light_frown", "worried"],
        "mouth": ["closed_mouth", "parted_lips"],
        "extras": ["tears", "tearing_up", "half-closed_eyes", "tareme", "eyelashes"],
    },
    "sensual": {
        "core": ["seductive_smile", "aroused", "blush", "heavy_breathing", "light_smile"],
        "mouth": ["parted_lips", "open_mouth", "licking_lips", "lips", "saliva"],
        "extras": ["half-closed_eyes", "sweat", "shiny_skin", "heart-shaped_pupils", "eyelashes", "body_blush"],
    },
}

SPECIES_ARCHETYPES = {
    "human": [],
    "cat": ["animal_ears", "cat_ears", "cat_tail", "animal_ear_fluff", "cat_girl"],
    "fox": ["animal_ears", "fox_ears", "fox_tail", "animal_ear_fluff", "fox_girl"],
    "rabbit": ["animal_ears", "rabbit_ears", "rabbit_tail", "rabbit_girl"],
    "wolf": ["animal_ears", "wolf_ears", "wolf_tail", "animal_ear_fluff", "wolf_girl"],
    "elf": ["elf", "pointy_ears", "long_pointy_ears"],
    "demon": ["demon_horns", "demon_tail", "demon_wings", "demon_girl", "horns", "wings", "tail"],
    "angel": ["angel", "angel_wings", "feathered_wings", "white_wings", "halo", "wings"],
    "dragon": ["dragon_horns", "dragon_tail", "dragon_wings", "dragon_girl", "horns", "tail"],
    "vampire": ["vampire", "fangs", "pointy_ears", "pale_skin"],
    "fairy": ["fairy", "fairy_wings", "pointy_ears", "wings"],
}

# Framing -> visibility flags
FRAMING_PROFILES = {
    "full_body": {"shows_legs": True, "shows_feet": True, "shows_torso": True},
    "cowboy_shot": {"shows_legs": True, "shows_feet": False, "shows_torso": True},
    "upper_body": {"shows_legs": False, "shows_feet": False, "shows_torso": True},
    "portrait": {"shows_legs": False, "shows_feet": False, "shows_torso": False},
    "close-up": {"shows_legs": False, "shows_feet": False, "shows_torso": False},
}

CAMERA_ANGLES = [
    "from_above", "from_below", "from_side", "from_behind", "dutch_angle",
    "profile", "foreshortening", "perspective", "straight-on",
]

GAZE_TAGS = [
    "looking_at_viewer", "looking_to_the_side", "looking_back",
    "looking_up", "looking_down", "looking_afar", "closed_eyes",
]

POSTURE_GROUPS = {
    "standing": {
        "base": ["standing"],
        "compatible_poses": [
            "hand_on_own_hip", "hands_on_own_hips", "arms_behind_back", "crossed_arms",
            "hand_up", "arm_up", "v", "contrapposto", "leaning_forward", "head_tilt",
            "hand_in_pocket", "hands_in_pockets", "pointing", "waving", "outstretched_arm",
            "hand_on_own_chest", "own_hands_together", "adjusting_hair", "standing_on_one_leg",
            "arm_at_side", "arms_at_sides", "salute", "finger_to_mouth",
        ],
    },
    "sitting": {
        "base": ["sitting"],
        "compatible_poses": [
            "crossed_legs", "wariza", "seiza", "yokozuwari", "knees_up", "indian_style",
            "leaning_forward", "head_tilt", "hand_on_own_cheek", "hand_on_own_chin",
            "own_hands_together", "hugging_own_legs", "arm_support", "head_rest",
            "spread_legs", "hand_on_own_knee", "hands_on_own_thighs", "finger_to_mouth",
            "reclining",
        ],
    },
    "lying": {
        "base": ["lying"],
        "compatible_poses": [
            "on_back", "on_side", "on_stomach", "arms_up", "arms_behind_head",
            "spread_legs", "knees_up", "head_tilt", "looking_up", "arm_support",
            "hand_on_own_chest", "pillow_hug", "hair_spread_out", "arched_back",
        ],
    },
    "kneeling": {
        "base": ["kneeling"],
        "compatible_poses": [
            "on_one_knee", "seiza", "leaning_forward", "hand_on_own_chest",
            "own_hands_clasped", "praying", "head_tilt", "hands_on_own_thighs",
            "arms_behind_back", "arched_back",
        ],
    },
    "action": {
        "base": ["walking", "running", "jumping", "floating", "flying", "dancing", "fighting_stance"],
        "compatible_poses": [
            "floating_hair", "wind", "outstretched_arms", "outstretched_arm",
            "arm_up", "turning_head", "looking_back", "dynamic_pose", "midair",
            "foreshortening", "leg_up", "dutch_angle",
        ],
    },
}

# Cohesive Outfit Archetypes (tagged with rating tier & gender compatibility)
OUTFIT_ARCHETYPES = [
    {
        "name": "school_uniform",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["school_uniform", "serafuku", "sailor_collar", "pleated_skirt"],
        "tops": ["shirt", "white_shirt", "collared_shirt", "blazer", "cardigan", "sweater_vest"],
        "bottoms": ["skirt", "pleated_skirt", "plaid_skirt", "miniskirt"],
        "sleeves": ["long_sleeves", "short_sleeves", "sleeves_rolled_up"],
        "neck": ["necktie", "neckerchief", "ribbon", "bowtie", "neck_ribbon"],
        "legs": ["thighhighs", "kneehighs", "socks", "pantyhose", "loose_socks", "zettai_ryouiki"],
        "feet": ["loafers", "shoes", "uwabaki", "mary_janes"],
        "accessories": ["school_bag", "hair_ribbon", "hairclip", "hairband", "wristwatch", "buttons"],
        "color_slots": ["skirt", "necktie", "ribbon", "thighhighs", "socks", "cardigan", "sailor_collar"],
        "scenes": ["classroom", "sunny_outdoors", "cherry_blossom", "city_street", "rooftop", "library"],
    },
    {
        "name": "male_school_uniform",
        "rating": "sfw",
        "genders": ["male"],
        "core": ["school_uniform", "collared_shirt", "pants"],
        "tops": ["gakuran", "blazer", "dress_shirt", "white_shirt", "sweater_vest", "open_jacket"],
        "bottoms": ["pants", "black_pants", "grey_pants"],
        "sleeves": ["long_sleeves", "sleeves_rolled_up"],
        "neck": ["necktie", "loose_necktie", "black_necktie", "red_necktie"],
        "legs": ["socks"],
        "feet": ["loafers", "sneakers", "shoes"],
        "accessories": ["school_bag", "backpack", "belt", "wristwatch", "buttons"],
        "color_slots": ["jacket", "shirt", "pants", "necktie"],
        "scenes": ["classroom", "sunny_outdoors", "cherry_blossom", "city_street", "rooftop", "library"],
    },
    {
        "name": "casual_modern",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["casual"],
        "tops": ["t-shirt", "shirt", "hoodie", "sweater", "jacket", "cardigan", "crop_top", "tank_top", "off-shoulder_shirt", "denim_jacket"],
        "bottoms": ["shorts", "denim_shorts", "jeans", "pants", "skirt", "miniskirt", "pleated_skirt", "high-waist_skirt"],
        "sleeves": ["short_sleeves", "long_sleeves", "sleeves_past_wrists", "sleeveless", "open_jacket", "open_hoodie"],
        "neck": ["choker", "necklace", "scarf", "pendant"],
        "legs": ["socks", "thighhighs", "bare_legs", "leggings"],
        "feet": ["sneakers", "boots", "ankle_boots", "sandals", "shoes"],
        "accessories": ["bag", "shoulder_bag", "backpack", "baseball_cap", "beret", "beanie", "headphones", "bracelet", "earrings", "belt", "smartphone", "sunglasses"],
        "color_slots": ["shirt", "jacket", "hoodie", "sweater", "shorts", "skirt", "pants"],
        "scenes": ["city_street", "cafe", "sunny_outdoors", "cozy_bedroom", "cherry_blossom", "rooftop", "night_city"],
    },
    {
        "name": "winter_streetwear",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["winter_clothes", "coat"],
        "tops": ["coat", "trench_coat", "duffel_coat", "winter_coat", "turtleneck_sweater", "ribbed_sweater", "down_jacket", "fur-trimmed_coat"],
        "bottoms": ["pants", "skirt", "plaid_skirt", "jeans"],
        "sleeves": ["long_sleeves", "sleeves_past_wrists"],
        "neck": ["scarf", "plaid_scarf", "fur_collar"],
        "legs": ["pantyhose", "black_pantyhose", "thighhighs", "leggings"],
        "feet": ["boots", "knee_boots", "fur-trimmed_boots", "lace-up_boots"],
        "accessories": ["gloves", "mittens", "beret", "beanie", "earmuffs", "handbag", "buttons", "breath"],
        "color_slots": ["coat", "scarf", "sweater", "gloves", "skirt", "pantyhose"],
        "scenes": ["snowy_winter", "city_street", "night_city", "cafe"],
    },
    {
        "name": "formal_dress",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["formal", "dress"],
        "tops": ["evening_gown", "long_dress", "strapless_dress", "off-shoulder_dress", "sleeveless_dress", "backless_dress", "cocktail_dress", "frilled_dress"],
        "bottoms": [],
        "sleeves": ["bare_shoulders", "bare_arms", "detached_sleeves", "puffy_sleeves", "see-through_sleeves"],
        "neck": ["necklace", "pearl_necklace", "choker", "pendant", "collarbone"],
        "legs": ["pantyhose", "bare_legs", "side_slit"],
        "feet": ["high_heels", "strappy_heels", "pumps"],
        "accessories": ["earrings", "dangle_earrings", "elbow_gloves", "bridal_gauntlets", "tiara", "bracelet", "ring", "jewelry", "lace_trim", "gold_trim", "brooch"],
        "color_slots": ["dress", "gloves", "ribbon", "choker"],
        "scenes": ["castle_hall", "night_city", "starry_fantasy", "studio_minimal", "rooftop"],
    },
    {
        "name": "formal_suit",
        "rating": "sfw",
        "genders": ["male", "female"],
        "core": ["formal", "suit"],
        "tops": ["suit_jacket", "dress_shirt", "white_shirt", "vest", "waistcoat", "tuxedo", "double-breasted"],
        "bottoms": ["pants", "black_pants", "pencil_skirt"],
        "sleeves": ["long_sleeves", "cuffs", "buttoned_cuffs"],
        "neck": ["necktie", "bowtie", "ascot", "collar"],
        "legs": ["pantyhose"],
        "feet": ["dress_shoes", "high_heels", "loafers", "black_footwear"],
        "accessories": ["gloves", "white_gloves", "black_gloves", "wristwatch", "brooch", "lapels", "belt", "pocket_watch", "glasses", "ring"],
        "color_slots": ["suit", "jacket", "vest", "necktie", "shirt", "gloves"],
        "scenes": ["night_city", "castle_hall", "library", "cafe", "studio_minimal", "city_street"],
    },
    {
        "name": "gothic_lolita",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["lolita_fashion", "gothic_lolita", "dress", "frills"],
        "tops": ["frilled_dress", "collared_dress", "puffy_sleeves", "juliet_sleeves", "corset", "lace"],
        "bottoms": ["petticoat", "layered_skirt"],
        "sleeves": ["long_sleeves", "puffy_long_sleeves", "puffy_short_sleeves", "frilled_sleeves", "wide_sleeves"],
        "neck": ["ribbon_choker", "choker", "bowtie", "frilled_choker", "cross_necklace"],
        "legs": ["thighhighs", "lace-trimmed_legwear", "striped_thighhighs", "pantyhose", "frilled_thighhighs"],
        "feet": ["mary_janes", "cross-laced_footwear", "high_heels", "platform_footwear"],
        "accessories": ["headdress", "lolita_hairband", "bonnet", "mini_top_hat", "parasol", "lace_trim", "ribbon", "bow", "wrist_cuffs", "rose", "lace_gloves"],
        "color_slots": ["dress", "bow", "ribbon", "thighhighs", "hairband", "umbrella"],
        "scenes": ["castle_hall", "starry_fantasy", "library", "cafe", "studio_minimal"],
    },
    {
        "name": "maid_outfit",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["maid", "apron", "maid_headdress", "dress"],
        "tops": ["maid_apron", "frilled_apron", "white_apron", "black_dress", "frills"],
        "bottoms": ["frilled_skirt"],
        "sleeves": ["puffy_short_sleeves", "long_sleeves", "detached_sleeves", "wrist_cuffs"],
        "neck": ["choker", "bowtie", "neck_ribbon", "frilled_collar"],
        "legs": ["white_thighhighs", "black_thighhighs", "pantyhose", "garter_straps", "zettai_ryouiki"],
        "feet": ["mary_janes", "high_heels", "black_footwear"],
        "accessories": ["tray", "holding_tray", "teacup", "teapot", "lace_trim", "ribbon", "hair_ribbon", "back_bow"],
        "color_slots": ["dress", "apron", "ribbon", "thighhighs"],
        "scenes": ["cafe", "castle_hall", "cozy_bedroom", "studio_minimal"],
    },
    {
        "name": "traditional_japanese",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["japanese_clothes", "kimono", "obi"],
        "tops": ["kimono", "yukata", "furisode", "haori", "floral_print", "print_kimono"],
        "bottoms": ["hakama", "hakama_skirt"],
        "sleeves": ["wide_sleeves", "long_sleeves"],
        "neck": ["sash", "obijime", "obiage"],
        "legs": ["tabi"],
        "feet": ["geta", "zouri", "sandals"],
        "accessories": ["hair_flower", "kanzashi", "hair_stick", "folding_fan", "oil-paper_umbrella", "tassel", "paper_lantern", "kinchaku", "gold_trim"],
        "color_slots": ["kimono", "hakama", "flower", "ribbon"],
        "scenes": ["shrine_festival", "cherry_blossom", "autumn_park", "onsen_bath", "snowy_winter"],
    },
    {
        "name": "traditional_chinese",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["chinese_clothes"],
        "tops": ["china_dress", "hanfu", "mandarin_collar", "sleeveless_dress", "floral_print"],
        "bottoms": ["side_slit"],
        "sleeves": ["wide_sleeves", "sleeveless", "detached_sleeves", "bare_shoulders"],
        "neck": ["gold_trim", "tassel", "chinese_knot"],
        "legs": ["pantyhose", "bare_legs", "thighs"],
        "feet": ["high_heels", "flats", "shoes"],
        "accessories": ["double_bun", "bun_cover", "hair_stick", "hair_flower", "folding_fan", "tassel_earrings", "lantern", "bracelet", "silk"],
        "color_slots": ["dress", "ribbon", "flower"],
        "scenes": ["shrine_festival", "night_city", "castle_hall", "studio_minimal", "cherry_blossom"],
    },
    {
        "name": "fantasy_warrior",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["fantasy", "armor", "weapon"],
        "tops": ["breastplate", "shoulder_armor", "pauldrons", "armored_dress", "cape", "cloak", "tabard", "tunic", "bodysuit"],
        "bottoms": ["faulds", "pants", "pleated_skirt", "belt"],
        "sleeves": ["gauntlets", "vambraces", "arm_guards", "bracer", "gloves"],
        "neck": ["scarf", "brooch", "high_collar", "capelet"],
        "legs": ["thighhighs", "greaves", "pantyhose"],
        "feet": ["armored_boots", "thigh_boots", "knee_boots", "boots"],
        "accessories": ["sword", "holding_sword", "katana", "spear", "polearm", "shield", "sheath", "belt_pouch", "gold_trim", "buckle", "leather"],
        "color_slots": ["cape", "armor", "gloves", "dress", "cloak"],
        "scenes": ["fantasy_ruins", "starry_fantasy", "sunny_outdoors", "castle_hall", "snowy_winter"],
    },
    {
        "name": "fantasy_mage",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["fantasy", "magic"],
        "tops": ["robe", "cloak", "cape", "capelet", "dress", "hood", "layered_clothes"],
        "bottoms": ["long_skirt", "skirt", "pants"],
        "sleeves": ["wide_sleeves", "long_sleeves", "detached_sleeves", "sleeves_past_wrists"],
        "neck": ["brooch", "necklace", "pendant", "gem", "ascot"],
        "legs": ["thighhighs", "pantyhose"],
        "feet": ["boots", "lace-up_boots", "shoes"],
        "accessories": ["witch_hat", "wizard_hat", "staff", "holding_staff", "wand", "book", "open_book", "grimoire", "magic_circle", "glowing", "crystal", "gold_trim", "star_\\(symbol\\)", "belt_pouch"],
        "color_slots": ["robe", "cloak", "cape", "dress", "hat"],
        "scenes": ["starry_fantasy", "library", "fantasy_ruins", "castle_hall", "autumn_park"],
    },
    {
        "name": "scifi_cyberpunk",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["science_fiction", "cyberpunk"],
        "tops": ["bodysuit", "plugsuit", "pilot_suit", "cropped_jacket", "jacket", "tactical_clothes", "skin_tight", "neon_trim"],
        "bottoms": ["pants", "shorts", "bike_shorts", "thigh_holster"],
        "sleeves": ["fingerless_gloves", "gloves", "mechanical_arms", "arm_strap"],
        "neck": ["choker", "headphones", "headset", "goggles_around_neck"],
        "legs": ["thighhighs", "thigh_strap", "leggings", "asymmetrical_legwear"],
        "feet": ["boots", "thigh_boots", "combat_boots", "sneakers"],
        "accessories": ["gun", "holding_gun", "rifle", "handgun", "energy_sword", "goggles", "visor_cap", "holographic_interface", "zipper", "belt", "pouch", "earpiece"],
        "color_slots": ["bodysuit", "jacket", "gloves", "shorts"],
        "scenes": ["night_city", "rooftop", "studio_minimal", "starry_fantasy"],
    },
    {
        "name": "idol_stage",
        "rating": "sfw",
        "genders": ["female"],
        "core": ["idol", "idol_clothes", "frills"],
        "tops": ["frilled_dress", "sleeveless_dress", "crop_top", "off-shoulder_dress", "capelet", "layered_dress"],
        "bottoms": ["layered_skirt", "pleated_skirt", "miniskirt", "frilled_skirt"],
        "sleeves": ["detached_sleeves", "puffy_short_sleeves", "wrist_cuffs", "fingerless_gloves", "gloves"],
        "neck": ["choker", "neck_ribbon", "bowtie", "collar"],
        "legs": ["thighhighs", "asymmetrical_legwear", "thigh_strap", "zettai_ryouiki"],
        "feet": ["boots", "high_heels", "ankle_boots", "shoes"],
        "accessories": ["microphone", "holding_microphone", "star_hair_ornament", "mini_crown", "hair_bow", "ribbon", "bracelet", "earrings", "musical_note", "sparkle"],
        "color_slots": ["dress", "skirt", "bow", "ribbon", "thighhighs"],
        "scenes": ["concert_stage", "studio_minimal", "night_city"],
    },
    {
        "name": "sportswear",
        "rating": "sfw",
        "genders": ["female", "male"],
        "core": ["sportswear"],
        "tops": ["track_jacket", "tank_top", "t-shirt", "sports_bra", "gym_shirt", "jersey", "sleeveless_shirt"],
        "bottoms": ["shorts", "bike_shorts", "dolphin_shorts", "gym_shorts", "track_pants", "yoga_pants"],
        "sleeves": ["short_sleeves", "sleeveless", "open_jacket", "sweatband", "wristband"],
        "neck": ["towel_around_neck", "whistle_around_neck"],
        "legs": ["socks", "bare_legs", "ankle_socks"],
        "feet": ["sneakers", "shoes"],
        "accessories": ["water_bottle", "sweat", "headphones", "baseball_cap", "duffel_bag", "ponytail"],
        "color_slots": ["jacket", "shorts", "shirt", "sports_bra"],
        "scenes": ["sunny_outdoors", "city_street", "rooftop", "studio_minimal"],
    },
    {
        "name": "swimwear_beach",
        "rating": "suggestive",
        "genders": ["female"],
        "core": ["swimsuit"],
        "tops": ["bikini", "one-piece_swimsuit", "frilled_bikini", "string_bikini", "halterneck", "front-tie_bikini_top", "strapless_bikini", "o-ring_bikini", "side-tie_bikini_bottom", "highleg_swimsuit"],
        "bottoms": ["sarong", "bikini_skirt", "denim_shorts"],
        "sleeves": ["bare_shoulders", "bare_arms"],
        "neck": ["choker", "necklace", "flower"],
        "legs": ["bare_legs", "thighs", "navel", "midriff", "cleavage", "collarbone"],
        "feet": ["barefoot", "sandals", "flip-flops"],
        "accessories": ["straw_hat", "sun_hat", "sunglasses", "hair_flower", "hibiscus", "swim_ring", "beachball", "towel", "beach_umbrella", "wet", "shiny_skin", "bracelet", "anklet"],
        "color_slots": ["bikini", "one-piece_swimsuit", "flower", "ribbon"],
        "scenes": ["summer_beach", "poolside", "sunny_outdoors"],
    },
    {
        "name": "lingerie_boudoir",
        "rating": "suggestive",
        "genders": ["female"],
        "core": ["underwear", "lingerie"],
        "tops": ["bra", "babydoll", "camisole", "corset", "see-through", "frilled_bra", "lace-trimmed_bra", "open_shirt", "naked_shirt"],
        "bottoms": ["panties", "frilled_panties", "lace-trimmed_panties", "side-tie_panties", "highleg_panties", "thong"],
        "sleeves": ["bare_shoulders", "bare_arms", "strap_slip"],
        "neck": ["choker", "lace_choker", "collarbone", "cleavage"],
        "legs": ["thighhighs", "garter_belt", "garter_straps", "fishnet_pantyhose", "pantyhose", "thighs", "thigh_gap", "navel", "midriff"],
        "feet": ["barefoot", "high_heels"],
        "accessories": ["lace_trim", "ribbon", "bow", "pillow", "bed_sheet", "nail_polish", "earrings", "revealing_clothes"],
        "color_slots": ["bra", "panties", "thighhighs", "choker", "ribbon"],
        "scenes": ["cozy_bedroom", "studio_minimal"],
    },
    {
        "name": "playboy_bunny",
        "rating": "suggestive",
        "genders": ["female"],
        "core": ["playboy_bunny", "leotard", "rabbit_ears"],
        "tops": ["strapless_leotard", "highleg_leotard", "black_leotard", "detached_collar", "bowtie"],
        "bottoms": ["rabbit_tail"],
        "sleeves": ["bare_shoulders", "bare_arms", "wrist_cuffs", "white_wrist_cuffs", "gloves"],
        "neck": ["collarbone", "cleavage"],
        "legs": ["pantyhose", "black_pantyhose", "fishnet_pantyhose", "thighhighs", "thighs"],
        "feet": ["high_heels", "pumps"],
        "accessories": ["tray", "wine_glass", "cocktail_glass", "shiny_clothes", "nail_polish", "earrings"],
        "color_slots": ["leotard", "pantyhose", "bowtie"],
        "scenes": ["night_city", "cafe", "cozy_bedroom", "studio_minimal", "castle_hall"],
    },
    {
        "name": "nsfw_nude_artistic",
        "rating": "nsfw",
        "genders": ["female"],
        "core": ["nude", "completely_nude", "breasts", "nipples"],
        "tops": ["bare_shoulders", "bare_arms", "collarbone", "bare_back"],
        "bottoms": ["navel", "stomach", "thighs", "ass", "pussy", "pubic_hair", "female_pubic_hair", "cleft_of_venus"],
        "sleeves": [],
        "neck": ["choker", "necklace"],
        "legs": ["bare_legs", "thigh_gap"],
        "feet": ["barefoot", "toes"],
        "accessories": ["bed_sheet", "towel", "wet", "shiny_skin", "sweat", "steaming_body", "hair_over_breasts", "armpits", "nail_polish"],
        "color_slots": ["choker", "ribbon"],
        "scenes": ["cozy_bedroom", "onsen_bath", "studio_minimal", "summer_beach"],
    },
    {
        "name": "nsfw_partially_undressed",
        "rating": "nsfw",
        "genders": ["female"],
        "core": ["undressing", "topless", "breasts_out", "nipples"],
        "tops": ["open_clothes", "open_shirt", "shirt_lift", "bra_lift", "clothes_lift", "no_bra", "bare_shoulders", "collarbone"],
        "bottoms": ["panties", "panty_pull", "skirt_lift", "no_panties", "bottomless", "pussy", "navel", "midriff", "thighs", "ass"],
        "sleeves": ["long_sleeves", "sleeves_past_wrists"],
        "neck": ["choker", "necktie"],
        "legs": ["thighhighs", "pantyhose", "torn_pantyhose", "garter_belt", "garter_straps", "fishnets"],
        "feet": ["barefoot", "high_heels"],
        "accessories": ["sweat", "shiny_skin", "clothing_aside", "strap_slip", "areola_slip", "puffy_nipples"],
        "color_slots": ["shirt", "panties", "thighhighs", "skirt"],
        "scenes": ["cozy_bedroom", "onsen_bath", "classroom", "studio_minimal"],
    },
    {
        "name": "nsfw_intimate_couple",
        "rating": "nsfw",
        "genders": ["couple"],
        "core": ["sex", "hetero", "nude", "breasts", "nipples", "penis", "vaginal"],
        "tops": ["partially_undressed", "topless", "bare_shoulders", "collarbone", "sweat", "shiny_skin"],
        "bottoms": ["ass", "thighs", "pussy", "pussy_juice", "cum", "navel", "spread_legs"],
        "sleeves": [],
        "neck": ["choker", "kiss", "french_kiss", "hug"],
        "legs": ["thighhighs", "bare_legs"],
        "feet": ["barefoot"],
        "accessories": ["bed_sheet", "pillow", "heavy_breathing", "arched_back", "eye_contact", "interlocked_fingers", "happy_sex", "afterglow"],
        "color_slots": ["thighhighs", "choker"],
        "scenes": ["cozy_bedroom", "onsen_bath", "studio_minimal"],
    },
]

# Cohesive Environment & Lighting Scenes
SCENE_ARCHETYPES = {
    "sunny_outdoors": {
        "core": ["outdoors", "day", "sky", "blue_sky"],
        "elements": ["cloud", "cloudy_sky", "sunlight", "sunbeam", "tree", "grass", "nature", "flower", "field", "hill", "mountain", "bird", "wind", "lens_flare", "dappled_sunlight"],
        "effects": ["blurry_background", "depth_of_field", "floating_hair", "shadow", "backlighting"],
    },
    "cherry_blossom": {
        "core": ["outdoors", "cherry_blossoms", "petals", "falling_petals"],
        "elements": ["tree", "blue_sky", "day", "sunlight", "spring_\\(season\\)", "branch", "park", "bench", "wind", "flower"],
        "effects": ["blurry_background", "depth_of_field", "bokeh", "light_particles", "floating_hair", "dappled_sunlight"],
    },
    "autumn_park": {
        "core": ["outdoors", "autumn", "autumn_leaves"],
        "elements": ["maple_leaf", "falling_leaves", "tree", "forest", "park", "bench", "sunset", "orange_sky", "sunlight", "path", "wind"],
        "effects": ["blurry_background", "depth_of_field", "backlighting", "floating_hair", "bokeh"],
    },
    "summer_beach": {
        "core": ["outdoors", "beach", "ocean", "sky"],
        "elements": ["blue_sky", "cloud", "day", "sand", "water", "waves", "palm_tree", "sunlight", "horizon", "seagull", "seashell", "beach_umbrella", "summer", "sunset"],
        "effects": ["lens_flare", "reflection", "water_drop", "splashing", "wet", "floating_hair", "depth_of_field"],
    },
    "poolside": {
        "core": ["outdoors", "pool", "poolside", "water"],
        "elements": ["day", "sunlight", "blue_sky", "pool_ladder", "tiles", "swim_ring", "beachball", "chain-link_fence", "ripples", "summer"],
        "effects": ["wet", "water_drop", "reflection", "caustics", "lens_flare", "shiny_skin", "depth_of_field"],
    },
    "snowy_winter": {
        "core": ["outdoors", "winter", "snow"],
        "elements": ["snowing", "snowflakes", "bare_tree", "cloudy_sky", "day", "night", "breath", "city", "lamppost", "pine_tree", "mountain"],
        "effects": ["blurry_background", "depth_of_field", "bokeh", "cold", "light_particles"],
    },
    "city_street": {
        "core": ["outdoors", "city", "street", "building"],
        "elements": ["cityscape", "sky", "day", "sunset", "road", "sidewalk", "crosswalk", "power_lines", "utility_pole", "railing", "shop", "traffic_light", "bicycle", "fence"],
        "effects": ["depth_of_field", "blurry_background", "sunlight", "backlighting", "shadow", "perspective"],
    },
    "night_city": {
        "core": ["outdoors", "night", "city", "city_lights"],
        "elements": ["night_sky", "cityscape", "skyscraper", "street", "neon_lights", "lamppost", "building", "moon", "starry_sky", "railing", "rain", "puddle", "reflection"],
        "effects": ["bokeh", "glowing", "blurry_background", "depth_of_field", "backlighting", "chromatic_aberration"],
    },
    "rooftop": {
        "core": ["outdoors", "rooftop", "sky"],
        "elements": ["chain-link_fence", "railing", "cityscape", "blue_sky", "sunset", "cloud", "wind", "sunlight", "building", "horizon"],
        "effects": ["floating_hair", "backlighting", "lens_flare", "depth_of_field", "blurry_background"],
    },
    "cozy_bedroom": {
        "core": ["indoors", "bedroom", "bed"],
        "elements": ["on_bed", "bed_sheet", "pillow", "blanket", "window", "curtains", "sunlight", "lamp", "wooden_floor", "stuffed_toy", "couch", "morning", "evening"],
        "effects": ["depth_of_field", "blurry_background", "shadow", "light_rays", "soft_lighting"],
    },
    "classroom": {
        "core": ["indoors", "classroom"],
        "elements": ["school_desk", "school_chair", "chalkboard", "window", "curtains", "sunlight", "wooden_floor", "day", "sunset", "book", "notebook", "bag"],
        "effects": ["light_rays", "depth_of_field", "blurry_background", "shadow", "backlighting"],
    },
    "library": {
        "core": ["indoors", "library", "bookshelf"],
        "elements": ["book", "book_stack", "open_book", "desk", "chair", "window", "lamp", "wooden_floor", "candle", "curtains", "sunlight"],
        "effects": ["depth_of_field", "blurry_background", "light_rays", "shadow", "dust"],
    },
    "cafe": {
        "core": ["indoors", "cafe", "table"],
        "elements": ["chair", "window", "coffee", "coffee_cup", "teacup", "cake", "cake_slice", "parfait", "dessert", "plate", "spoon", "potted_plant", "lamp"],
        "effects": ["depth_of_field", "blurry_background", "bokeh", "sunlight", "shadow"],
    },
    "shrine_festival": {
        "core": ["outdoors", "shrine", "torii"],
        "elements": ["lantern", "paper_lantern", "stone_lantern", "east_asian_architecture", "night", "fireworks", "festival", "summer_festival", "tree", "stairs", "shimenawa", "moon", "bamboo"],
        "effects": ["glowing", "light_particles", "bokeh", "depth_of_field", "blurry_background"],
    },
    "onsen_bath": {
        "core": ["onsen", "steam", "water"],
        "elements": ["bath", "bathing", "partially_submerged", "rock", "wooden_bucket", "towel", "towel_on_head", "bamboo", "night", "lantern", "snow", "wet"],
        "effects": ["steaming_body", "wet_hair", "water_drop", "shiny_skin", "reflection", "blurry_background"],
    },
    "starry_fantasy": {
        "core": ["outdoors", "night", "night_sky", "starry_sky"],
        "elements": ["moon", "full_moon", "crescent_moon", "star_\\(sky\\)", "shooting_star", "milky_way", "aurora", "cloud", "magic_circle", "glowing", "floating_island", "fireflies", "mountain", "flower_field"],
        "effects": ["light_particles", "sparkle", "glowing", "backlighting", "floating_hair", "depth_of_field", "bokeh"],
    },
    "fantasy_ruins": {
        "core": ["outdoors", "ruins", "fantasy"],
        "elements": ["pillar", "arch", "castle", "stone_stairs", "overgrown", "vines", "moss", "sky", "cloud", "sunset", "moon", "fire", "embers", "smoke", "fog", "rock"],
        "effects": ["depth_of_field", "backlighting", "light_rays", "floating_hair", "wind", "shadow"],
    },
    "castle_hall": {
        "core": ["indoors", "castle"],
        "elements": ["stained_glass", "chandelier", "pillar", "throne", "curtains", "red_carpet", "candle", "candlestand", "window", "stairs", "rose", "rose_petals"],
        "effects": ["light_rays", "shadow", "depth_of_field", "blurry_background", "glowing", "sparkle"],
    },
    "concert_stage": {
        "core": ["stage", "stage_lights", "concert"],
        "elements": ["spotlight", "audience", "glowstick", "confetti", "musical_note", "sparkle", "star_\\(symbol\\)", "neon_lights", "microphone_stand"],
        "effects": ["lens_flare", "bokeh", "glowing", "light_particles", "backlighting", "depth_of_field"],
    },
    "studio_minimal": {
        "core": ["simple_background"],
        "elements": ["white_background", "grey_background", "black_background", "gradient_background", "pink_background", "blue_background", "purple_background", "yellow_background"],
        "effects": ["shadow", "drop_shadow", "sparkle", "petals", "feathers", "light_particles"],
    },
}

ART_STYLES = [
    ["anime_coloring"],
    ["painterly"],
    ["watercolor_\\(medium\\)", "traditional_media"],
    ["pastel_colors"],
    ["retro_artstyle", "1990s_\\(style\\)"],
    ["retro_artstyle", "1980s_\\(style\\)"],
    ["flat_color"],
    ["realistic", "depth_of_field"],
    ["colorful", "bokeh"],
    ["high_contrast", "backlighting"],
    ["muted_color"],
    ["monochrome", "greyscale"],
    ["monochrome", "greyscale", "spot_color"],
    ["sketch", "lineart", "traditional_media"],
]

# Standalone well-known character tags (without franchise suffix)
KNOWN_STANDALONE_CHARACTERS = [
    "hatsune_miku", "hakurei_reimu", "kirisame_marisa", "flandre_scarlet",
    "remilia_scarlet", "izayoi_sakuya", "konpaku_youmu", "patchouli_knowledge",
    "kochiya_sanae", "cirno", "frieren", "yor_briar", "raiden_shogun", "yae_miko",
    "kamisato_ayaka", "gawr_gura", "houshou_marine", "usada_pekora", "shirakami_fubuki",
    "hoshimachi_suisei", "minato_aqua", "megumin", "tohsaka_rin", "tifa_lockhart",
    "kitagawa_marin", "gotoh_hitori", "sakurajima_mai", "violet_evergarden",
    "kaname_madoka", "akemi_homura", "misaka_mikoto", "takarada_rikka", "shinomiya_kaguya",
    "fujiwara_chika", "makise_kurisu", "komi_shouko", "tokisaki_kurumi", "mori_calliope",
    "ninomae_ina'nis", "watson_amelia", "ouro_kronii", "tokoyami_towa", "nekomata_okayu",
    "inugami_korone", "shirogane_noel", "sakura_miko", "oozora_subaru", "shishiro_botan",
]

CHARACTER_FRANCHISE_SUFFIXES = (
    "\\(genshin_impact\\)", "\\(fate\\)", "\\(arknights\\)", "\\(azur_lane\\)",
    "\\(kancolle\\)", "\\(blue_archive\\)", "\\(umamusume\\)", "\\(honkai:_star_rail\\)",
    "\\(fire_emblem\\)", "\\(granblue_fantasy\\)", "\\(re:zero\\)", "\\(chainsaw_man\\)",
    "\\(nier:automata\\)", "\\(league_of_legends\\)", "\\(overwatch\\)", "\\(pokemon\\)",
    "\\(girls_und_panzer\\)", "\\(girls'_frontline\\)", "\\(princess_connect!\\)",
    "\\(xenoblade\\)", "\\(vocaloid\\)", "\\(konosuba\\)", "\\(sao\\)",
)

NON_CHARACTER_KEYWORDS = (
    "uniform", "emblem", "logo", "symbol", "creature", "cosplay", "armor", "weapon",
    "style", "medium", "costume", "ascension", "swimsuit", "bunny", "track", "dress",
    "maid", "casual", "summer", "ver.", "vision_", "slime_", "poke_ball", "manjuu",
    "commander_", "admiral_", "doctor_", "sensei_", "trainer_", "producer_", "saniwa_",
    "stand_", "duel_", "craft_essence", "saint_quartz", "excalibur", "gae_bolg",
    "lord_camelot", "kanshou_", "musou_isshin", "dodoco_", "boo_tao", "takodachi",
    "bloop_", "bibi_", "pekomon", "don-chan", "crow_", "neko_", "friend_", "bubba_",
    "peroro_", "mr._squeaks", "limiter_", "hilichurl", "crystalfly", "aranara",
    "originium_", "infection_monitor", "oripathy_", "rhodes_island", "rhine_lab",
    "dinergate", "ink_tank", "splattershot", "homu_", "e.g.o_", "employee_",
)


# ---------------------------------------------------------------------------
# 3. Main Generator Class
# ---------------------------------------------------------------------------

class TagPromptGenerator:
    def __init__(
        self,
        vocab_path: str | Path,
        seed: Optional[int] = None,
        max_rank: int = 6000,       # 6000 = 99% coverage; 3617 = count>=1000; 2467 = 95% coverage
        rank_alpha: float = 0.45,   # 0.0 = uniform, 0.45 = balanced diversity, 0.9 = corpus-like
    ) -> None:
        self.rng = random.Random(seed)
        self.max_rank = max_rank
        self.rank_alpha = rank_alpha

        with open(vocab_path, "r", encoding="utf-8") as f:
            self.raw_vocab: Dict[str, int] = json.load(f)

        # Since ID 2 = rank 1 ("solo"), rank = token_id - 1
        self.tag_rank: Dict[str, int] = {
            tag: idx - 1 for tag, idx in self.raw_vocab.items() if idx >= 2
        }
        self.valid_tags: Set[str] = self._sanitize_vocab(self.raw_vocab)
        self.mined = self._mine_vocab(self.valid_tags)

    def _is_safe_and_clean(self, tag: str) -> bool:
        if tag in META_AND_NOISE_EXACT:
            return False
        if YEAR_RE.match(tag):
            return False
        if EMOTICON_OR_SYMBOL_RE.match(tag):
            return False
        low = tag.lower()
        for bad in BLOCKED_SUBSTRINGS:
            if bad in low:
                return False
        return True

    def _sanitize_vocab(self, vocab: Dict[str, int]) -> Set[str]:
        return {
            tag
            for tag, idx in vocab.items()
            if idx >= 2
            and (idx - 1) <= self.max_rank
            and self._is_safe_and_clean(tag)
        }

    def _mine_vocab(self, tags: Set[str]) -> Dict[str, List[str]]:
        """Dynamically mine the loaded vocabulary for fine-grained diversity pools."""
        mined: Dict[str, List[str]] = {
            "characters": [],
            "hair_ornaments": [],
            "earrings": [],
            "chokers": [],
            "necklaces": [],
            "holding_sfw": [],
            "flowers": [],
            "prints": [],
            "backgrounds_simple": [],
            "fine_cloth_details": [],
        }

        for tag in sorted(tags):
            # Characters
            if tag in KNOWN_STANDALONE_CHARACTERS:
                mined["characters"].append(tag)
            elif any(tag.endswith(suf) for suf in CHARACTER_FRANCHISE_SUFFIXES):
                if not any(kw in tag for kw in NON_CHARACTER_KEYWORDS):
                    # Skip multi-parenthesis alt-costume variants to keep base character clean
                    if tag.count("\\(") == 1:
                        mined["characters"].append(tag)

            # Accessories & micro-details
            if tag.endswith("_hair_ornament") and "skull" not in tag:
                mined["hair_ornaments"].append(tag)
            elif tag.endswith("_earrings") and "skull" not in tag:
                mined["earrings"].append(tag)
            elif tag.endswith("_choker") and "spiked" not in tag:
                mined["chokers"].append(tag)
            elif tag.endswith("_necklace") and "skull" not in tag:
                mined["necklaces"].append(tag)
            elif tag.startswith("holding_"):
                if not any(
                    x in tag
                    for x in (
                        "condom", "sex_toy", "panties", "bra", "underwear", "whip",
                        "leash", "syringe", "skull", "gun", "knife", "sword", "weapon",
                        "axe", "scythe", "dagger", "polearm", "cigarette", "smoking",
                    )
                ):
                    mined["holding_sfw"].append(tag)
            elif tag.endswith("_flower") or tag.endswith("_rose"):
                mined["flowers"].append(tag)
            elif tag.endswith("_print") and not any(
                x in tag for x in ("skull", "bat", "spider", "paw_print_background")
            ):
                mined["prints"].append(tag)
            elif tag.endswith("_background") and any(
                c in tag for c in ("white", "grey", "black", "blue", "pink", "purple", "yellow", "green", "orange", "gradient", "simple")
            ):
                mined["backgrounds_simple"].append(tag)

        # Curated universal micro-details verified against vocab
        candidate_details = [
            "frills", "lace_trim", "ribbon_trim", "gold_trim", "silver_trim",
            "buttons", "zipper", "buckle", "pocket", "collar", "cuffs", "tassel",
            "brooch", "gem", "beads", "fingernails", "nail_polish", "eyelashes",
            "ring", "bracelet", "jewelry", "bow", "ribbon", "hair_ornament",
            "fine_fabric_emphasis", "embroidery", "silk", "satin",
        ]
        mined["fine_cloth_details"] = [t for t in candidate_details if t in tags]
        return mined

    def _valid(self, candidates: Sequence[str]) -> List[str]:
        return [t for t in candidates if t in self.valid_tags]

    def _rank_weight(self, tag: str) -> float:
        rank = self.tag_rank.get(tag, self.max_rank)
        return 1.0 / ((rank + 25.0) ** self.rank_alpha)

    def _pick(self, candidates: Sequence[str], k: int = 1) -> List[str]:
        """Rank-weighted sampling without replacement."""
        pool = self._valid(candidates)
        if not pool or k <= 0:
            return []
        k = min(k, len(pool))
        if self.rank_alpha <= 0.0:
            return self.rng.sample(pool, k)

        items = list(pool)
        weights = [self._rank_weight(t) for t in items]
        chosen: List[str] = []
        for _ in range(k):
            idx = self.rng.choices(range(len(items)), weights=weights, k=1)[0]
            chosen.append(items.pop(idx))
            weights.pop(idx)
        return chosen

    def _add_unique(self, target: List[str], seen: Set[str], tags: Sequence[str]) -> None:
        for t in tags:
            if t in self.valid_tags and t not in seen:
                seen.add(t)
                target.append(t)

    def _choose_rating(self, rating_mode: str, nsfw_rate: float) -> str:
        if rating_mode in ("sfw", "suggestive", "nsfw"):
            return rating_mode
        # "mixed" mode
        r = self.rng.random()
        if r < nsfw_rate * 0.55:
            return "nsfw"
        if r < nsfw_rate:
            return "suggestive"
        return "sfw"

    def _choose_subject_mode(self, rating: str) -> str:
        if rating == "nsfw":
            return self.rng.choices(
                ["solo_female", "couple", "duo_girls"],
                weights=[0.55, 0.30, 0.15],
            )[0]
        if rating == "suggestive":
            return self.rng.choices(
                ["solo_female", "duo_girls"],
                weights=[0.80, 0.20],
            )[0]
        return self.rng.choices(
            ["solo_female", "solo_male", "duo_girls", "couple", "duo_boys"],
            weights=[0.52, 0.16, 0.14, 0.12, 0.06],
        )[0]

    def generate_prompt(
        self,
        min_tags: int = 30,
        max_tags: int = 40,
        rating_mode: str = "mixed",
        nsfw_rate: float = 0.25,
        character_rate: float = 0.15,
    ) -> Dict[str, object]:
        target_len = self.rng.randint(min_tags, max_tags)
        rating = self._choose_rating(rating_mode, nsfw_rate)
        subject_mode = self._choose_subject_mode(rating)

        # Priority buckets: high-priority semantic anchors vs lower-priority embellishers
        core_tags: List[str] = []
        detail_tags: List[str] = []
        seen: Set[str] = set()

        # -------------------------------------------------------------------
        # A. Subject & Composition
        # -------------------------------------------------------------------
        if subject_mode == "solo_female":
            self._add_unique(core_tags, seen, ["solo", "1girl"])
            primary_gender = "female"
        elif subject_mode == "solo_male":
            self._add_unique(core_tags, seen, ["solo", "1boy", "male_focus"])
            primary_gender = "male"
        elif subject_mode == "duo_girls":
            self._add_unique(core_tags, seen, ["2girls", "multiple_girls"])
            if rating in ("suggestive", "nsfw") and self.rng.random() < 0.5:
                self._add_unique(core_tags, seen, ["yuri"])
            primary_gender = "female"
        elif subject_mode == "duo_boys":
            self._add_unique(core_tags, seen, ["2boys", "multiple_boys", "male_focus"])
            primary_gender = "male"
        else:  # couple
            self._add_unique(core_tags, seen, ["1girl", "1boy", "couple"])
            if rating == "nsfw":
                self._add_unique(core_tags, seen, ["hetero"])
            primary_gender = "couple"

        # -------------------------------------------------------------------
        # B. Style & Color Coherence Check
        # -------------------------------------------------------------------
        is_monochrome = False
        chosen_style: List[str] = []
        if self.rng.random() < 0.45:
            chosen_style = self._valid(self.rng.choice(ART_STYLES))
            is_monochrome = "monochrome" in chosen_style or "greyscale" in chosen_style

        # -------------------------------------------------------------------
        # C. Select Cohesive Outfit Archetype
        # -------------------------------------------------------------------
        gender_key = "couple" if subject_mode == "couple" and rating == "nsfw" else (
            "male" if primary_gender == "male" else "female"
        )
        matching_outfits = [
            o for o in OUTFIT_ARCHETYPES
            if o["rating"] == rating and gender_key in o["genders"]
        ]
        if not matching_outfits:
            matching_outfits = [
                o for o in OUTFIT_ARCHETYPES
                if gender_key in o["genders"] and o["rating"] != "nsfw"
            ]
        outfit = self.rng.choice(matching_outfits)

        # -------------------------------------------------------------------
        # D. Optional Named Character vs Original Character (OC)
        # -------------------------------------------------------------------
        use_character = (
            subject_mode == "solo_female"
            and self.mined["characters"]
            and self.rng.random() < character_rate
        )
        if use_character:
            char_tag = self._pick(self.mined["characters"], 1)[0]
            self._add_unique(core_tags, seen, [char_tag])
            if outfit["name"] not in ("nsfw_nude_artistic", "nsfw_partially_undressed"):
                if self.rng.random() < 0.45:
                    self._add_unique(detail_tags, seen, ["alternate_costume"])

        # -------------------------------------------------------------------
        # E. Framing & Camera
        # -------------------------------------------------------------------
        if outfit["rating"] in ("suggestive", "nsfw"):
            framing = self.rng.choices(
                ["full_body", "cowboy_shot", "upper_body"],
                weights=[0.45, 0.40, 0.15],
            )[0]
        else:
            framing = self.rng.choices(
                ["full_body", "cowboy_shot", "upper_body", "portrait", "close-up"],
                weights=[0.35, 0.30, 0.20, 0.10, 0.05],
            )[0]
        f_prof = FRAMING_PROFILES[framing]
        self._add_unique(core_tags, seen, [framing])

        if self.rng.random() < 0.55:
            self._add_unique(detail_tags, seen, self._pick(CAMERA_ANGLES, 1))

        # -------------------------------------------------------------------
        # F. Species & Body Traits
        # -------------------------------------------------------------------
        if not use_character and primary_gender != "couple":
            species_name = self.rng.choices(
                list(SPECIES_ARCHETYPES.keys()),
                weights=[0.62, 0.08, 0.06, 0.04, 0.04, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01],
            )[0]
            species_tags = list(SPECIES_ARCHETYPES[species_name])
            if primary_gender == "male":
                species_tags = [t.replace("_girl", "_boy") for t in species_tags]
            if species_tags:
                self._add_unique(core_tags, seen, self._pick(species_tags, min(3, len(species_tags))))

        # Skin tone & build
        if not is_monochrome and self.rng.random() < 0.30:
            self._add_unique(detail_tags, seen, self._pick(["pale_skin", "dark_skin", "tan"], 1))

        if primary_gender in ("female", "couple"):
            if f_prof["shows_torso"] and (rating in ("suggestive", "nsfw") or self.rng.random() < 0.45):
                bust = self.rng.choice(["small_breasts", "medium_breasts", "large_breasts"])
                self._add_unique(core_tags, seen, [bust])
                if rating in ("suggestive", "nsfw"):
                    self._add_unique(detail_tags, seen, ["breasts"])
            if self.rng.random() < 0.25:
                self._add_unique(detail_tags, seen, self._pick(["mature_female", "curvy", "toned", "tall_female"], 1))
        elif primary_gender == "male":
            if f_prof["shows_torso"] and self.rng.random() < 0.40:
                self._add_unique(detail_tags, seen, self._pick(["muscular", "muscular_male", "toned_male", "bishounen", "tall"], 1))

        # -------------------------------------------------------------------
        # G. Hair, Eyes, Face & Expression
        # -------------------------------------------------------------------
        if not use_character:
            h_gender = "male" if primary_gender == "male" else "female"
            h_len = self.rng.choice(HAIR_LENGTHS[h_gender])
            self._add_unique(core_tags, seen, [h_len])

            if not is_monochrome:
                self._add_unique(core_tags, seen, self._pick(HAIR_COLORS, 1))
                if self.rng.random() < 0.25:
                    self._add_unique(detail_tags, seen, self._pick(HAIR_COLOR_MODIFIERS, 1))

            style_pool = HAIR_STYLES["short"] if "short" in h_len else HAIR_STYLES["long"]
            self._add_unique(core_tags, seen, self._pick(style_pool, self.rng.randint(1, 2)))
            self._add_unique(detail_tags, seen, self._pick(HAIR_BANGS_AND_DETAILS, self.rng.randint(2, 3)))

            if not is_monochrome:
                self._add_unique(core_tags, seen, self._pick(EYE_COLORS, 1))
        else:
            # Even with named characters, hair physics/motion and eye details remain coherent
            self._add_unique(detail_tags, seen, self._pick(["floating_hair", "hair_between_eyes", "sidelocks", "wind"], 1))

        # Expression & Gaze
        if rating == "nsfw":
            mood = self.rng.choices(["sensual", "shy", "playful", "happy"], weights=[0.55, 0.25, 0.12, 0.08])[0]
        elif rating == "suggestive":
            mood = self.rng.choices(["playful", "shy", "sensual", "happy", "cool"], weights=[0.25, 0.25, 0.20, 0.20, 0.10])[0]
        else:
            mood = self.rng.choices(["happy", "cool", "shy", "playful", "melancholic"], weights=[0.35, 0.25, 0.18, 0.14, 0.08])[0]

        expr = EXPRESSION_CLUSTERS[mood]
        self._add_unique(core_tags, seen, self._pick(expr["core"], 1))
        self._add_unique(detail_tags, seen, self._pick(expr["mouth"], 1))
        self._add_unique(detail_tags, seen, self._pick(expr["extras"], self.rng.randint(1, 2)))
        self._add_unique(detail_tags, seen, self._pick(EYE_DETAILS, self.rng.randint(1, 2)))

        if self.rng.random() < 0.45:
            self._add_unique(detail_tags, seen, self._pick(FACIAL_DETAILS, self.rng.randint(1, 2)))

        gaze = self.rng.choices(
            GAZE_TAGS,
            weights=[0.52, 0.12, 0.10, 0.08, 0.07, 0.05, 0.06],
        )[0]
        if subject_mode in ("duo_girls", "couple", "duo_boys") and self.rng.random() < 0.45:
            gaze = "looking_at_another"
        self._add_unique(core_tags, seen, [gaze])

        # -------------------------------------------------------------------
        # H. Palette-Coordinated Outfit & Accessories
        # -------------------------------------------------------------------
        palette = self.rng.choice(PALETTES)
        self._add_unique(core_tags, seen, outfit["core"])

        # Add color-coordinated variants dynamically mined from tag_vocab.json
        if not is_monochrome and outfit["color_slots"]:
            chosen_slots = self.rng.sample(
                outfit["color_slots"],
                min(self.rng.randint(2, 4), len(outfit["color_slots"])),
            )
            for idx, slot in enumerate(chosen_slots):
                color = palette[idx % len(palette)]
                candidate = f"{color}_{slot}"
                if candidate in self.valid_tags:
                    self._add_unique(core_tags, seen, [candidate])

        # Layer outfit pieces respecting framing visibility
        if f_prof["shows_torso"] or framing in ("portrait", "close-up"):
            self._add_unique(core_tags, seen, self._pick(outfit["tops"], self.rng.randint(1, 3)))
            self._add_unique(detail_tags, seen, self._pick(outfit["sleeves"], self.rng.randint(1, 2)))
            self._add_unique(detail_tags, seen, self._pick(outfit["neck"], self.rng.randint(1, 2)))

        if f_prof["shows_legs"]:
            self._add_unique(core_tags, seen, self._pick(outfit["bottoms"], self.rng.randint(1, 2)))
            self._add_unique(detail_tags, seen, self._pick(outfit["legs"], self.rng.randint(1, 2)))

        if f_prof["shows_feet"]:
            self._add_unique(detail_tags, seen, self._pick(outfit["feet"], 1))

        self._add_unique(detail_tags, seen, self._pick(outfit["accessories"], self.rng.randint(2, 4)))

        # Optional dynamically mined hair ornament / jewelry for female/couple
        if primary_gender in ("female", "couple") and outfit["rating"] != "nsfw":
            if self.rng.random() < 0.45:
                self._add_unique(detail_tags, seen, self._pick(self.mined["hair_ornaments"], 1))
            if self.rng.random() < 0.35:
                self._add_unique(detail_tags, seen, self._pick(self.mined["earrings"], 1))

        # -------------------------------------------------------------------
        # I. Cohesive Pose & Relational Tags
        # -------------------------------------------------------------------
        if outfit["name"] == "nsfw_intimate_couple":
            pos_tag = self._pick(["missionary", "cowgirl_position", "doggystyle", "straddling", "lying", "on_bed"], 2)
            self._add_unique(core_tags, seen, pos_tag)
            self._add_unique(detail_tags, seen, self._pick(["hug", "holding_hands", "eye_contact", "blush", "sweat"], 2))
        else:
            if framing in ("portrait", "close-up"):
                posture_key = self.rng.choice(["standing", "sitting"])
            elif outfit["name"] in ("lingerie_boudoir", "nsfw_nude_artistic", "nsfw_partially_undressed"):
                posture_key = self.rng.choices(["lying", "sitting", "kneeling", "standing"], weights=[0.40, 0.30, 0.15, 0.15])[0]
            else:
                posture_key = self.rng.choices(
                    ["standing", "sitting", "action", "kneeling", "lying"],
                    weights=[0.45, 0.25, 0.15, 0.08, 0.07],
                )[0]

            posture = POSTURE_GROUPS[posture_key]
            self._add_unique(core_tags, seen, self._pick(posture["base"], 1))
            self._add_unique(detail_tags, seen, self._pick(posture["compatible_poses"], self.rng.randint(2, 3)))

            if subject_mode in ("duo_girls", "couple", "duo_boys"):
                rel = self._pick(["holding_hands", "hug", "back-to-back", "arm_around_shoulder", "cheek-to-cheek", "face-to-face", "heads_together"], 1)
                self._add_unique(core_tags, seen, rel)

        # -------------------------------------------------------------------
        # J. Cohesive Environment, Lighting & Style
        # -------------------------------------------------------------------
        scene_name = self.rng.choice(outfit["scenes"])
        scene = SCENE_ARCHETYPES[scene_name]
        self._add_unique(core_tags, seen, scene["core"])

        if scene_name == "studio_minimal":
            # Pick exactly ONE simple background color so they don't collide
            self._add_unique(core_tags, seen, self._pick(scene["elements"], 1))
            self._add_unique(detail_tags, seen, self._pick(scene["effects"], self.rng.randint(1, 2)))
        else:
            self._add_unique(detail_tags, seen, self._pick(scene["elements"], self.rng.randint(3, 5)))
            self._add_unique(detail_tags, seen, self._pick(scene["effects"], self.rng.randint(2, 3)))

        if chosen_style:
            self._add_unique(detail_tags, seen, chosen_style)

        # -------------------------------------------------------------------
        # K. Exact Length Calibration (min_tags .. max_tags)
        # -------------------------------------------------------------------
        # Combine priority-ordered core_tags + detail_tags
        combined = list(core_tags) + list(detail_tags)

        # If still below target_len, pad with contextually safe micro-details
        if len(combined) < target_len:
            safe_padding_pool: List[str] = []
            safe_padding_pool.extend(scene["elements"] if scene_name != "studio_minimal" else [])
            safe_padding_pool.extend(scene["effects"])
            safe_padding_pool.extend(outfit["accessories"])
            if f_prof["shows_torso"]:
                safe_padding_pool.extend(outfit["tops"])
                safe_padding_pool.extend(outfit["sleeves"])
                safe_padding_pool.extend(outfit["neck"])
            if f_prof["shows_legs"]:
                safe_padding_pool.extend(outfit["legs"])
            safe_padding_pool.extend(EYE_DETAILS)
            safe_padding_pool.extend(HAIR_BANGS_AND_DETAILS)
            safe_padding_pool.extend(self.mined["fine_cloth_details"])
            if rating in ("suggestive", "nsfw"):
                safe_padding_pool.extend(["shiny_skin", "sweat", "blush", "thighs", "collarbone", "cleavage", "navel"])

            valid_pad = [t for t in safe_padding_pool if t in self.valid_tags and t not in seen]
            self.rng.shuffle(valid_pad)
            needed = target_len - len(combined)
            for t in valid_pad[:needed]:
                seen.add(t)
                combined.append(t)

        # If above target_len, keep all core_tags and randomly trim excess detail_tags
        if len(combined) > target_len:
            if len(core_tags) >= target_len:
                combined = core_tags[:target_len]
            else:
                keep_details = target_len - len(core_tags)
                trimmed_details = detail_tags[:keep_details]
                combined = core_tags + trimmed_details

        # Final sanity filter: remove monochrome-clashing colors if any slipped in
        if is_monochrome and "spot_color" not in combined:
            color_prefixes = tuple(f"{c}_" for c in COLORS if c not in ("black", "white", "grey"))
            combined = [t for t in combined if not t.startswith(color_prefixes)]

        token_ids = [self.raw_vocab[t] for t in combined]
        return {
            "tags": combined,
            "token_ids": token_ids,
            "count": len(combined),
            "meta": {
                "rating": rating,
                "subject": subject_mode,
                "outfit": outfit["name"],
                "scene": scene_name,
                "framing": framing,
                "character_mode": use_character,
            },
        }


def format_tags(tags: Sequence[str], replace_underscores: bool = False, unescape_parens: bool = False) -> str:
    out = []
    for t in tags:
        s = t
        if unescape_parens:
            s = s.replace("\\(", "(").replace("\\)", ")")
        if replace_underscores:
            s = s.replace("_", " ")
        out.append(s)
    return ", ".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate semantically coherent, diverse tag prompts from tag_vocab.json."
    )
    parser.add_argument("--vocab", type=str, default="tag_vocab.json", help="Path to tag_vocab.json")
    parser.add_argument("-n", "--num-prompts", type=int, default=10, help="Number of prompts to generate")
    parser.add_argument("--min-tags", type=int, default=30, help="Minimum tags per prompt (default: 30)")
    parser.add_argument("--max-tags", type=int, default=40, help="Maximum tags per prompt (default: 40)")
    parser.add_argument(
        "--rating",
        choices=["sfw", "suggestive", "nsfw", "mixed"],
        default="mixed",
        help="Content rating mode (default: mixed)",
    )
    parser.add_argument(
        "--nsfw-rate",
        type=float,
        default=0.30,
        help="Combined suggestive+nsfw probability when --rating=mixed (default: 0.30)",
    )
    parser.add_argument(
        "--character-rate",
        type=float,
        default=0.15,
        help="Probability of sampling a named character from vocab (default: 0.15)",
    )
    parser.add_argument(
        "--tier",
        choices=["in_dist", "balanced", "diverse", "longtail"],
        default="balanced",
        help=(
            "Sampling preset based on corpus rank stats: "
            "in_dist (top 1,280 / 90%% mass, alpha=0.80), "
            "balanced (top 3,617 / count>=1k, alpha=0.45), "
            "diverse (top 6,043 / 99%% mass, alpha=0.30), "
            "longtail (all 10,830 tags, alpha=0.10)"
        ),
    )
    parser.add_argument("--max-rank", type=int, default=None, help="Override preset max tag rank")
    parser.add_argument("--rank-alpha", type=float, default=None, help="Override preset Zipf alpha")
    parser.add_argument("--report-stats", action="store_true", help="Print rank-band stats of generated batch")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--replace-underscores", action="store_true", help="Replace '_' with spaces in output")
    parser.add_argument("--unescape-parens", action="store_true", help="Convert '\\(' to '(' in output")
    parser.add_argument("--output-jsonl", type=str, default=None, help="Optional path to save JSONL with tags & token IDs")
    parser.add_argument("--show-meta", action="store_true", help="Print archetype/scene metadata header per prompt")
    args = parser.parse_args()

    if args.min_tags > args.max_tags:
        raise ValueError("--min-tags must be <= --max-tags")

    TIER_PRESETS = {
        "in_dist":  (1280, 0.80),  # 90% corpus mass; mirrors training distribution closely
        "balanced": (3617, 0.45),  # All count >= 1,000 tags; best quality-to-diversity trade-off
        "diverse":  (6043, 0.30),  # 99% corpus mass; high variety, still skips count < ~150 tail
        "longtail": (10830, 0.10), # Stress-testing rare tags
    }
    preset_rank, preset_alpha = TIER_PRESETS[args.tier]
    max_rank = args.max_rank if args.max_rank is not None else preset_rank
    rank_alpha = args.rank_alpha if args.rank_alpha is not None else preset_alpha

    gen = TagPromptGenerator(args.vocab, seed=args.seed, max_rank=max_rank, rank_alpha=rank_alpha)
    results = [
        gen.generate_prompt(
            min_tags=args.min_tags,
            max_tags=args.max_tags,
            rating_mode=args.rating,
            nsfw_rate=args.nsfw_rate,
            character_rate=args.character_rate,
        )
        for _ in range(args.num_prompts)
    ]

    if args.output_jsonl:
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(results)} prompts to {args.output_jsonl}")
    else:
        for i, item in enumerate(results, 1):
            prompt_str = format_tags(
                item["tags"],  # type: ignore[arg-type]
                replace_underscores=args.replace_underscores,
                unescape_parens=args.unescape_parens,
            )
            if args.show_meta:
                m = item["meta"]
                print(f"[{i} | {item['count']} tags | {m}]")
            print(prompt_str)
            if args.show_meta:
                print()

    if args.report_stats:
            bands = [
                ("1-10", 1, 10), ("11-100", 11, 100), ("101-500", 101, 500),
                ("501-1,000", 501, 1000), ("1,001-2,000", 1001, 2000),
                ("2,001-5,000", 2001, 5000), ("5,001+", 5001, 10**9),
            ]
            all_ranks = [gen.tag_rank[t] for item in results for t in item["tags"]]  # type: ignore[index]
            total = max(1, len(all_ranks))
            unique_used = len({t for item in results for t in item["tags"]})  # type: ignore[index]
            print(f"\n--- Generated Prompt Batch Stats ({len(results)} prompts, {total} tag slots, {unique_used} unique tags) ---")
            for label, lo, hi in bands:
                cnt = sum(1 for r in all_ranks if lo <= r <= hi)
                print(f"  rank {label:>11}: {100.0 * cnt / total:5.1f}%  ({cnt})")


if __name__ == "__main__":
    main()