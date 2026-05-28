import time
from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup

options = Options()
options.add_argument("--headless=new")
options.add_argument("--disable-gpu")
options.add_argument("--window-size=1920,1080")
options.add_argument("--lang=en-US")

driver = webdriver.Edge(options=options)

url = "https://kamernet.nl/en/for-rent/rooms-amsterdam"
print(f"Loading: {url}")
driver.get(url)

try:
    WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
    time.sleep(3)
except:
    pass

html = driver.page_source
soup = BeautifulSoup(html, "lxml")

links = soup.find_all("a", href=True)
listing_links = [a for a in links if "/for-rent/" in a.get("href", "")]

print(f"\nTotal <a> tags: {len(links)}")
print(f"Links with '/for-rent/': {len(listing_links)}")

if listing_links:
    print("\nFirst 10 listing links:")
    for a in listing_links[:10]:
        print(f"  {a.get('href')}")
        print(f"    Text: {a.get_text(' ', strip=True)[:100]}")
        print(f"    HTML snippet: {str(a)[:300]}")
        print()
else:
    print("\nNo listing links found. Page title:", soup.title.string if soup.title else "N/A")
    print("\nBody text (first 1000 chars):")
    text = soup.get_text(" ", strip=True)
    print(text[:1000])
    print("\nUnique href values (first 20):")
    seen = set()
    for a in links:
        h = a.get("href", "")
        if h not in seen:
            seen.add(h)
            print(f"  {h}")
            if len(seen) >= 20:
                break

driver.quit()