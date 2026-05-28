CITIES = [
    "amsterdam",
    "rotterdam",
    "the-hague",
    "utrecht",
    "eindhoven",
    "groningen",
    "tilburg",
    "almere",
    "breda",
    "nijmegen",
    "arnhem",
    "haarlem",
    "enschede",
    "leiden",
    "dordrecht",
    "maastricht",
    "delft",
    "zwolle",
    "leeuwarden",
    "den-bosch",
]

DISTANCES_KM = ["0", "1", "2", "5", "10", "20"]

PROPERTY_TYPES = [
    "Room", "Apartment", "Studio", "Anti-squat",
    "Student Housing", "Furnished", "Short Term", "Long Term",
]

MAX_RENTS = [
    "100", "200", "300", "400", "500", "600", "700", "800", "900",
    "1000", "1100", "1200", "1300", "1400", "1500", "1750", "2000",
    "2250", "2500", "2750", "3000", "3250", "3500", "3750", "4000",
    "4250", "4500", "4750", "5000", "5250", "5500", "5750", "6000",
]

MIN_SIZES = [
    "6", "8", "10", "12", "14", "16", "18", "20", "22", "24",
    "26", "28", "30", "32", "34", "36", "38", "40", "45", "50",
    "60", "70", "80", "90", "100",
]

ROOM_TYPES = [
    "Room", "Studio", "Student Housing", "Short Term",
    "Apartment", "Anti-squat", "Furnished", "Long Term",
]

FURNISHING_OPTIONS = ["Uncarpeted", "Unfurnished", "Furnished"]

FACILITIES = [
    "Private bathroom", "Private kitchen",
    "Private toilet", "Internet available",
]

AVAILABILITY_OPTIONS = ["Indefinite period", "Temporary"]

IDEAL_TENANT_COUNTS = ["1", "2", "3", "4", "5"]

GENDER_OPTIONS = ["male", "female"]

AGE_RANGE = list(range(16, 100))

STATUS_OPTIONS = ["Student", "Working", "Working student", "Looking for a job"]

OTHER_OPTIONS = ["Smoking inside allowed", "Pets inside allowed"]

ROOMMATES_NUMBER = ["None", "4 or less", "8 or less", "More than 8"]

ROOMMATES_GENDER = ["Male", "Female", "Mixed"]

OWNER_TYPES = ["Private owner", "Real estate agent", "Roommate", "Other"]

BASE_URL = "https://kamernet.nl/en/for-rent/rooms-{city}"
LISTING_DETAIL_URL = "https://kamernet.nl"

REQUEST_DELAY = 1.5
MAX_LISTINGS_PER_CITY = 600
TARGET_TOTAL_LISTINGS = 10000

OUTPUT_PATH = "data/raw/listings.csv"