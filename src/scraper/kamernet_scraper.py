import re
import time
import csv
import os
import random
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException
from tqdm import tqdm

from .config import (
    CITIES, BASE_URL, REQUEST_DELAY,
    MAX_LISTINGS_PER_CITY, TARGET_TOTAL_LISTINGS, OUTPUT_PATH,
)


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,nl;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "DNT": "1",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}


SKIP_DETAIL_PAGES = os.environ.get("KAMERNET_SKIP_DETAILS", "1") == "1"


def create_driver():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(f"user-agent={HEADERS['User-Agent']}")
    options.add_argument("--lang=en-US")
    options.add_experimental_option("excludeSwitches", ["enable-logging"])
    return webdriver.Edge(options=options)


def scrape_listing_cards_for_city(city, driver=None):
    results = []
    seen = set()
    page = 1

    while page <= 30 and len(results) < MAX_LISTINGS_PER_CITY:
        url = (
            BASE_URL.format(city=city)
            if page == 1
            else f"{BASE_URL.format(city=city)}?pageNo={page}"
        )

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                break
            soup = BeautifulSoup(resp.text, "lxml")
        except Exception as e:
            print(f"  Error loading page {page}: {e}")
            break

        cards = soup.select("a[href*='/for-rent/']")

        cards_by_url = {}
        for card in cards:
            href = card.get("href", "")
            if not href:
                continue
            full_url = href if href.startswith("http") else f"https://kamernet.nl{href}"
            if full_url not in cards_by_url:
                cards_by_url[full_url] = []
            cards_by_url[full_url].append(card)

        found_new = False
        for full_url, url_cards in cards_by_url.items():
            if full_url in seen:
                continue

            combined_text = " ".join(c.get_text(" ", strip=True) for c in url_cards)

            if not re.search(r"€\s*\d", combined_text):
                continue
            if not re.search(r"\d+\s*m²", combined_text):
                continue

            listing = parse_listing_card(combined_text, full_url)
            if listing and listing.get("price") and listing.get("size_m2"):
                results.append(listing)
                seen.add(full_url)
                found_new = True

        if not found_new:
            break

        time.sleep(REQUEST_DELAY + random.uniform(0, 0.8))
        page += 1

    return results


def parse_listing_card(text, url):
    try:
        listing = {"url": url}

        price_match = re.search(r"€\s*([\d,.]+)", text)
        if price_match:
            listing["price"] = float(price_match.group(1).replace(",", ""))

        size_match = re.search(r"(\d+(?:\.\d+)?)\s*m²", text)
        if size_match:
            listing["size_m2"] = float(size_match.group(1))

        city_match = re.search(r"/for-rent/\w+-([\w-]+?)/", url)
        if city_match:
            raw_city = city_match.group(1)
            listing["city"] = raw_city.replace("-", " ").title()

        room_match = re.search(
            r"/for-rent/(room|studio|apartment|anti-squat|student-housing|furnished|short-term|long-term)-",
            url,
        )
        if room_match:
            raw_type = room_match.group(1)
            type_map = {
                "room": "Room", "studio": "Studio", "apartment": "Apartment",
                "anti-squat": "Anti-squat", "student-housing": "Student Housing",
                "furnished": "Furnished", "short-term": "Short Term",
                "long-term": "Long Term",
            }
            listing["room_type"] = type_map.get(raw_type, raw_type.title())

        lower_text = text.lower()
        if "furnished" in lower_text:
            listing["furnishing"] = "Furnished"
        elif "unfurnished" in lower_text:
            listing["furnishing"] = "Unfurnished"
        elif "uncarpeted" in lower_text:
            listing["furnishing"] = "Uncarpeted"
        else:
            listing["furnishing"] = ""

        listing["includes_utilities"] = (
            "yes" if "incl" in lower_text and "utilities" in lower_text else "no"
        )

        date_match = re.search(
            r"(?:from| )(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s*\d{4})",
            text, re.IGNORECASE,
        )
        listing["available_date"] = date_match.group(1).strip() if date_match else ""

        return listing
    except Exception:
        return None


def scrape_detail_page(url, driver):
    try:
        driver.get(url)
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        time.sleep(1.5)
        soup = BeautifulSoup(driver.page_source, "lxml")
        text = soup.get_text(" ", strip=True).lower()
    except Exception:
        return {}

    filters = {}

    facilities_options = [
        "private bathroom", "private kitchen", "private toilet", "internet available",
    ]
    found_facilities = [f for f in facilities_options if f in text]
    filters["facilities"] = ";".join(found_facilities)

    availability = []
    if "indefinite" in text and "period" in text:
        availability.append("Indefinite period")
    if "temporary" in text:
        availability.append("Temporary")
    filters["availability"] = ";".join(availability)

    for count in ["1", "2", "3", "4", "5"]:
        if re.search(rf"\b{count}\b.*tenant", text) or re.search(rf"tenant.*\b{count}\b", text):
            filters["ideal_tenant_count"] = count
            break
    else:
        filters["ideal_tenant_count"] = ""

    if re.search(r"\bmale\b", text) and ("gender" in text or "tenant" in text):
        filters["gender"] = "male"
    elif re.search(r"\bfemale\b", text) and ("gender" in text or "tenant" in text):
        filters["gender"] = "female"
    else:
        filters["gender"] = ""

    age_match = re.search(r"(?:age|aged?)\s*[:]?\s*(\d{2})(?:\s*[-–]\s*(\d{2}))?", text)
    if age_match:
        filters["age_min"] = age_match.group(1)
        filters["age_max"] = age_match.group(2) if age_match.group(2) else age_match.group(1)
    else:
        filters["age_min"] = ""
        filters["age_max"] = ""

    status_options = ["student", "working student", "working", "looking for a job"]
    found_status = [s for s in status_options if s in text]
    filters["status"] = ";".join(found_status)

    other_options = ["smoking inside allowed", "pets inside allowed"]
    found_other = [o for o in other_options if o in text]
    filters["other"] = ";".join(found_other)

    roommates_map = {
        "none": "None", "no roommates": "None",
        "4 or less": "4 or less", "4orless": "4 or less",
        "8 or less": "8 or less", "8orless": "8 or less",
        "more than 8": "More than 8",
    }
    filters["roommates_number"] = ""
    for key, val in roommates_map.items():
        if key in text:
            filters["roommates_number"] = val
            break

    if re.search(r"\bmale\b", text) and "roommate" in text:
        filters["roommates_gender"] = "Male"
    elif re.search(r"\bfemale\b", text) and "roommate" in text:
        filters["roommates_gender"] = "Female"
    elif re.search(r"\bmixed\b", text) and "roommate" in text:
        filters["roommates_gender"] = "Mixed"
    else:
        filters["roommates_gender"] = ""

    owner_options = {
        "private owner": "Private owner", "real estate agent": "Real estate agent",
        "roommate": "Roommate",
    }
    filters["owner_type"] = ""
    for key, val in owner_options.items():
        if key in text:
            filters["owner_type"] = val
            break
    if not filters["owner_type"] and "owner" in text and "agent" in text:
        filters["owner_type"] = "Real estate agent"

    return filters


def save_listings(listings, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if not listings:
        return

    fieldnames = list(listings[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(listings)


def run_scraper():
    print("=" * 60)
    print("Kamernet House Rent Scraper")
    print("=" * 60)

    all_listings_by_city = []

    print("\n[Phase 1] Scraping listing cards (using requests)...")
    for city in CITIES:
        total_so_far = sum(len(l) for l in all_listings_by_city)
        if total_so_far >= TARGET_TOTAL_LISTINGS:
            break

        print(f"\n  City: {city}")
        cards = scrape_listing_cards_for_city(city)
        all_listings_by_city.append(cards)
        total = sum(len(l) for l in all_listings_by_city)
        print(f"  Scraped {len(cards)} listings (Total: {total})")

    all_listings = []
    for city_listings in all_listings_by_city:
        all_listings.extend(city_listings)

    print(f"\n[Phase 1 Complete] {len(all_listings)} listings with basic info")

    if SKIP_DETAIL_PAGES:
        print("\n[Phase 2] Detail page scraping SKIPPED (set KAMERNET_SKIP_DETAILS=0 to enable)")
        print("  Basic features (price, size, city, type, furnishing) are sufficient.")
    else:
        print("\n[Phase 2] Enriching with detail page data (using Edge headless)...")
        driver = create_driver()
        enriched = 0
        for listing in tqdm(all_listings, desc="Scraping details"):
            filters = scrape_detail_page(listing["url"], driver)
            if filters:
                listing.update(filters)
                enriched += 1
            time.sleep(REQUEST_DELAY + random.uniform(0, 0.5))
        driver.quit()
        print(f"\n[Phase 2 Complete] Enriched {enriched}/{len(all_listings)} listings")

    for listing in all_listings:
        for field in [
            "facilities", "availability", "ideal_tenant_count",
            "gender", "age_min", "age_max", "status", "other",
            "roommates_number", "roommates_gender", "owner_type",
        ]:
            if field not in listing:
                listing[field] = ""

    save_listings(all_listings, OUTPUT_PATH)
    print(f"\nData saved to: {OUTPUT_PATH}")
    print(f"Total listings: {len(all_listings)}")

    return all_listings


if __name__ == "__main__":
    run_scraper()