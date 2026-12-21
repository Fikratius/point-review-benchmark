"""Read a public MP4 rendition of an approved recording in a disposable test."""
import html
from html.parser import HTMLParser
import http.client
import json
from pathlib import Path
import re
import ssl
import time
from urllib.parse import urlsplit, urlencode, urljoin, parse_qs

MAX_BYTES = 192 * 1024**2
PAGE_MAX = 3 * 1024**2
DOMAINS = ('t.me', 'telesco.pe', 'vkvideo.ru', 'vk.com', 'vk.ru', 'vkvideo.net', 'vk-cdn.net',
           'vk-cdn.ru', 'vkuser.net', 'vkuseraudio.net', 'vkuserlive.net',
           'userapi.com', 'vk-cdn.com', 'vkusercdn.net',
           'vkuservideo.net', 'mycdn.me', 'vkcdn.ru', 'vkuservideo.ru')


class Stop(Exception):
    """Only non-sensitive, fixed codes are suitable for CI logs."""


def widget(identifier):
    if not re.fullmatch(r'-?\d{1,15}_\d{1,15}', identifier):
        raise Stop('missing_or_invalid_identifier')
    owner, video = identifier.split('_')
    return 'https://vkvideo.ru/video_ext.php?' + urlencode(dict(oid=owner, id=video))


def check_target(url):
    if not isinstance(url, str) or not re.fullmatch(r'https://[!-~]{1,12000}', url):
        raise Stop('invalid_url')
    p = urlsplit(url)
    host = p.hostname or ''
    if (p.username is not None or p.password is not None or p.port not in (443,None)
            or not any(host == d or host.endswith('.' + d) for d in DOMAINS)
            or not re.fullmatch(r'[a-z0-9.-]+',host) or '\\' in url or p.fragment):
        raise Stop('unapproved_destination')
    return host, p.path + ('?' + p.query if p.query else '')


def canonical_redirect(source, location):
    """Only an official HTTPS embed for the same recording. No login or gate URLs."""
    target = urljoin(source,location)
    check_target(target)
    original, new = urlsplit(source), urlsplit(target)
    old_pair, next_pair = parse_qs(original.query), parse_qs(new.query)
    if (new.hostname not in ('vkvideo.ru','vk.com','vk.ru')
            or new.path != '/video_ext.php' or original.path != new.path
            or not {'oid','id'} <= old_pair.keys()
            or any(next_pair.get(k) != old_pair[k] for k in ('oid','id'))
            or not set(next_pair) <= {'oid','id','hd','autoplay','js_api'}):
        raise Stop('noncanonical_redirect')
    return target


def read(url, phase, limit, destination=None):
    host, target = check_target(url)
    conn = http.client.HTTPSConnection(host, timeout=30, context=ssl.create_default_context())
    deadline = time.monotonic() + 180
    try:
        conn.request('GET', target, headers={'User-Agent':'PointReviewBenchmark/1.0'})
        with conn.getresponse() as reply:
            if phase == 'embed' and reply.status in (301,302,307,308):
                location = reply.getheader('Location','')
                if re.search('captcha|challenge|login|authcheck',location,re.I):
                    raise Stop('player_requires_access')
                return read(canonical_redirect(url,location),'canonical',limit)
            if reply.status != 200:
                raise Stop(f'{phase}_http_{reply.status}')
            size = int(reply.getheader('Content-Length') or 0)
            if size > limit:
                raise Stop(phase+'_too_large')
            if destination is None:
                page = reply.read(limit+1)
                if len(page) > limit:
                    raise Stop('page_limit')
                return page.decode(reply.headers.get_content_charset() or 'utf-8','replace')
            if not reply.getheader('Content-Type','').split(';')[0] in ('video/mp4','application/octet-stream'):
                raise Stop('unexpected_content_type')
            received = 0
            with Path(destination).open('xb') as f:
                while True:
                    if time.monotonic() > deadline:
                        raise Stop('transfer_timeout')
                    chunk = reply.read(min(limit+1-received, 2**18))
                    if not chunk:
                        break
                    if not received and chunk[4:8] != b'ftyp':
                        raise Stop('not_mp4')
                    received += len(chunk)
                    if received > limit:
                        raise Stop('byte_cap')
                    f.write(chunk)
            if not received or (size and received != size):
                raise Stop('incomplete')
            return received
    finally:
        conn.close()


class PublicDocument(HTMLParser):
    """Inspect standard media declarations and error categories. Never log page text."""
    def __init__(self, page):
        super().__init__()
        self.videos = []
        self.text = []
        self.active = True
        self.scripts = 0
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ('script','style'):
            self.scripts += int(tag=='script')
            self.active = False
        if tag in ('video','source') and a.get('src'):
            self.videos.append(a['src'])
        if tag=='meta' and a.get('property') in ('og:video','og:video:url','og:video:secure_url'):
            self.videos.append(a.get('content') or '')

    def handle_endtag(self, tag):
        if tag in ('script','style'):
            self.active = True

    def handle_data(self, text):
        if self.active:
            self.text.append(text.strip())


def page_state(page):
    """Distinguish a refusal from generic terms in bundled interface code."""
    doc = PublicDocument(page)
    words = ' '.join(doc.text).lower()
    return dict(
        requires_javascript=bool(re.search('javascript|enable js',words)),
        player_error=bool(re.search('недоступ|огранич|запре|удал[её]н|ошиб|не найден|not available|unavailable|cannot|error|deleted|disabled',words)),
        login=bool(re.search('авториз|войдите|войти|log in|sign in|restrict|access denied',words)),
        verification=bool(re.search('подтверд|провер|капч|робот|captcha|human|verify|robot',words)),
        html_sources=len(doc.videos), script_tags=doc.scripts, visible_words=len(words.split()),
        mp4_mentioned='.mp4' in page, hls_mentioned='.m3u8' in page,
        embed_configuration=bool(re.search(r'playerParams|player_params|videoParams',page)),
        stream_fields=len(re.findall(r'(?:url(?:144|240|360|480|720|1080)|contentUrl)',page)),
        title_gate=bool(re.search(r'<title[^>]*>[^<]*(?:captcha|подтвердите|проверка|error|ошибка|login|доступ ограничен|недоступно)',page,re.I)),
        challenge=bool(re.search(r'challenge\.html|<form[^>]*(?:captcha|challenge)|(?:id|class)=["\'][^"\']*captcha', page, re.I)),
        denied=bool(re.search(r'video_unavailable|access_denied|видео недоступно|доступ к видео ограничен|доступ запрещён|войдите, чтобы',page,re.I)),
        captcha_word=bool(re.search('captcha',page,re.I)),
        mp4_fields=len(re.findall(r'"url(?:144|240|360|480|720|1080)"\s*:\s*"https:',page)),
        public_video_element=bool(re.search(r'<video\b', page, re.I)),
        page_kib=len(page)//1024)


def public_media(page):
    # Only ordinary MP4s provided to the anonymous embedded player. Never
    # submit forms, execute a challenge or obtain a user session.
    state = page_state(page)
    if any(state[k] for k in ('challenge','denied','title_gate','player_error','login','verification')):
        raise Stop('player_requires_access')
    options = {}
    for candidate in PublicDocument(page).videos:
        if candidate.startswith('https://') and urlsplit(candidate).path.lower().endswith('.mp4'):
            check_target(candidate)
            return candidate
    for quality, url in re.findall(r'"url(240|360|480|720)"\s*:\s*("(?:[^"\\]|\\.)*")',html.unescape(page)):
        candidate = html.unescape(json.loads(url))
        if candidate.startswith('https://'):
            options[int(quality)] = candidate
    for height in (480,360,240,720):
        if height in options:
            check_target(options[height])
            return options[height]
    raise Stop('no_public_mp4')


class ChannelPost(HTMLParser):
    """Resolve a single post by its public identifier, never a neighboring message."""
    def __init__(self, identifier):
        super().__init__()
        self.identifier = identifier
        self.selected = False
        self.candidates = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'data-post' in a:
            self.selected = a['data-post'] == self.identifier
        if self.selected and tag in ('video','source') and a.get('src'):
            self.candidates.append(a['src'])

    def video(self):
        if len(set(self.candidates)) != 1:
            raise Stop('missing_or_ambiguous_post')
        host, _ = check_target(self.candidates[0])
        if not re.fullmatch(r'cdn[0-9]+\.telesco\.pe',host):
            raise Stop('unapproved_channel_cdn')
        return self.candidates[0]


def fetch(identifier, dest):
    match = re.fullmatch(r'([A-Za-z0-9_]{5,32})/([1-9]\d{0,10})',identifier)
    if match:
        channel, post = match.groups()
        doc = ChannelPost(identifier)
        doc.feed(read(f'https://t.me/s/{channel}?before={int(post)+1}','listing',PAGE_MAX))
        return read(doc.video(),'content',MAX_BYTES,dest)
    url = widget(identifier)
    page = read(url,'embed',PAGE_MAX)
    state = page_state(page)
    print(json.dumps(dict(stage='player',**state)),flush=True)
    try:
        source = public_media(page)
    except Stop as exc:
        if str(exc) != 'no_public_mp4' or not state['script_tags']:
            raise
        # A non-embeddable video may have a public watch page. Check its
        # own player once. Never use an alternate URL after a denial.
        source = rendered_source('https://vkvideo.ru/video' + identifier)
    return read(source,'media',MAX_BYTES,dest)


def rendered_source(url):
    """Test a JS-only player using the stock browser on the CI runner.

    Only standard public source elements are accepted. No session export,
    stream interception or authentication is used.
    """
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.common.by import By
    import shutil
    driver = shutil.which('chromedriver')
    if not driver:
        raise Stop('missing_browser_driver')
    opts = webdriver.ChromeOptions()
    opts.add_argument('--headless')
    opts.add_argument('--mute-audio')
    with webdriver.Chrome(options=opts, service=Service(driver)) as browser:
        browser.set_page_load_timeout(30)
        browser.get(url)
        for attempt in range(2):
            time.sleep(10)
            words = browser.find_element(By.TAG_NAME,'body').text.lower()
            videos = browser.find_elements(By.CSS_SELECTOR,'video')
            verification = bool(re.search('captcha|verify|human|robot|провер|капч|подтверд|робот',words))
            denied = bool(re.search('unavailable|not available|denied|sign in to watch|войдите, чтобы|регион|недоступ|огранич|запре|ошиб|not found|не найден|удал[её]н|access restricted|blocked|forbidden',words))
            elements = [el for el in videos if el.is_displayed()]
            correct_page = urlsplit(browser.current_url).path == urlsplit(url).path
            buttons = browser.find_elements(By.CSS_SELECTOR,'button[aria-label],button[title]')
            play = [c for c in buttons if (c.get_dom_attribute('aria-label') or c.get_dom_attribute('title') or '').casefold()
                    in ('play','play video','воспроизвести','воспроизвести видео') and c.is_displayed()]
            print(json.dumps(dict(stage='render',videos=len(videos),verification=verification,
                                  denied=denied,words=len(words.split()),visible=len(elements),
                                  play_buttons=len(play),same_page=correct_page,
                                  frames=len(browser.find_elements(By.TAG_NAME,'iframe')),
                                  blobs=sum((el.get_dom_attribute('src') or '').startswith('blob:') for el in elements))),flush=True)
            if verification or denied:
                raise Stop('public_playback_unavailable')
            if elements or attempt or not correct_page or len(play)!=1:
                break
            play[0].click()  # Standard, visible player control only.
        if len(elements) != 1 or urlsplit(browser.current_url).path != urlsplit(url).path:
            raise Stop('no_unique_public_player')
        for el in elements:
            src = el.get_dom_attribute('src')
            if src and src.startswith('https://') and not re.search(r'\.(m3u8|mpd)$',urlsplit(src).path,re.I):
                check_target(src)
                return src
    raise Stop('no_public_source_element')
