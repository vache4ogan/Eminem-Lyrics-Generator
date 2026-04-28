import cloudscraper
import time
from bs4 import BeautifulSoup, Comment
from time import sleep
import random

# Создаем "умный" сессионный объект
scraper = cloudscraper.create_scraper()

url = 'https://www.azlyrics.com/e/eminem.html'


def get_songs(url):
    try:
        # Теперь мы используем scraper вместо requests
        response = scraper.get(url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Ваш поиск элементов
        items = soup.find_all('div', class_='listalbum-item')
        
        results = []
        for item in items:
            a = item.find('a')
            if a:
                results.append("https://www.azlyrics.com/" + a['href'])
        
        return results

    except Exception as e:
        print(f"Ошибка: {e}")
        return []

def get_sound_text(links: list):
    with open('data.txt', 'w', encoding='utf-8') as f:
        for link in links:
            try:
                    
                response = scraper.get(link)
                soup = BeautifulSoup(response.text, 'html.parser')
                comment = soup.find(string=lambda text: isinstance(text, Comment) and "Usage of azlyrics.com content" in text)
                lyrics_div = comment.parent
        
                lyrics = lyrics_div.get_text(separator='\n', strip=True)

                f.write(lyrics)
                f.flush()
                print(lyrics)
            except:
                print('Error')
            sleep(random.uniform(3, 7))


            




links = get_songs(url)
print(links)
get_sound_text(links)