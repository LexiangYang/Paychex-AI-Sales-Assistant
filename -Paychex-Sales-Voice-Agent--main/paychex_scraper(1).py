"""
Paychex 官网产品信息爬虫
========================
用途：为 Capstone 项目爬取 Paychex 产品页面内容，供后续向量化和 RAG 使用。

使用方法：
    pip install requests beautifulsoup4 trafilatura
    python paychex_scraper.py

输出：
    - paychex_products.json  （结构化数据，含 url / title / content / category）
    - paychex_products/      （每个页面一个 .txt 文件，方便调试查看）
"""

import json
import os
import time
import hashlib
import re
from urllib.parse import urljoin, urlparse
from datetime import datetime

import requests
from bs4 import BeautifulSoup

# ============================================================
# 配置
# ============================================================

BASE_URL = "https://www.paychex.com"

# Paychex 产品/服务相关的种子页面（seed URLs）
# 这些是网站导航里所有产品相关的入口页
SEED_URLS = [
    # ---------- 核心产品页 ----------
    "/payroll",
    "/payroll/compare-payroll-solutions",
    "/payroll/small-business-payroll",
    "/payroll/enterprise-payroll",
    "/payroll/paychex-pre-check",
    # ---------- HR ----------
    "/human-resources",
    "/human-resources/hr-packages",
    "/human-resources/hr-consulting",
    "/human-resources/hr-analytics",
    "/human-resources/workers-compensation",
    "/human-resources/learning-management-system",
    "/human-resources/sui",
    "/peo",
    # ---------- 招聘 & 人才管理 ----------
    "/talent-management",
    "/talent-management/employee-engagement",
    "/hiring/ai-assisted-recruiting",
    "/hiring/recruiting-applicant-tracking",
    "/hiring/employment-screening-background-checks",
    "/hiring/employee-onboarding-software",
    # ---------- 时间 & 出勤 ----------
    "/time-attendance",
    "/time-attendance/time-clock",
    "/time-attendance/workforce-management-software",
    # ---------- 员工福利 ----------
    "/employee-benefits",
    "/employee-benefits/benefits-administration",
    "/employee-benefits/lifestyle-benefits",
    "/retirement-services",
    "/group-health-insurance",
    "/group-health-insurance/voluntary-benefits",
    # ---------- 保险 ----------
    "/business-insurance",
    "/business-insurance/commercial-auto-insurance",
    "/business-insurance/general-liability-insurance",
    "/business-insurance/commercial-umbrella-insurance",
    "/business-insurance/cyber-liability-insurance",
    "/business-insurance/business-owner-policy",
    "/business-insurance/employment-practices-liability-insurance",
    # ---------- 财务服务 ----------
    "/expense-management",
    "/payment-processing",
    "/funding-solutions",
    "/tax-services",
    # ---------- 按企业规模 ----------
    "/startup-services",
    "/business-solutions/self-employed",
    "/business-solutions/small-business-solutions",
    "/business-solutions/midsize-business-solutions",
    "/business-solutions/large-business-solutions",
    "/business-solutions",
    # ---------- 按行业 ----------
    "/industries",
    "/industries/restaurants-and-hospitality",
    "/industries/professional-services",
    "/industries/retail",
    "/industries/skilled-trades",
    "/industries/senior-living",
    "/industries/healthcare",
    "/industries/manufacturing",
    "/industries/nonprofit",
    # ---------- 集成 & 其他 ----------
    "/integrations",
    "/how-paychex-works",
    "/corporate/ai-at-paychex",
    # ---------- 产品发布 ----------
    "/product-releases",
]

# 爬取时只保留这些路径前缀下的链接（避免爬到博客、新闻等无关内容）
ALLOWED_PATH_PREFIXES = [
    "/payroll",
    "/human-resources",
    "/peo",
    "/talent-management",
    "/hiring",
    "/time-attendance",
    "/employee-benefits",
    "/retirement",
    "/group-health",
    "/business-insurance",
    "/expense-management",
    "/payment-processing",
    "/funding",
    "/tax-services",
    "/startup",
    "/business-solutions",
    "/industries",
    "/integrations",
    "/how-paychex-works",
    "/corporate/ai-at-paychex",
    "/product-releases",
]

# 排除的 URL 模式
EXCLUDED_PATTERNS = [
    "/login",
    "/support",
    "/newsroom",
    "/worx",      # 博客
    "/glossary",
    "/calculators",
    "/locations",
    "/careers",
    "/corporate/corporate-responsibility",
    "/state-resources",
    "#",
    "javascript:",
    ".pdf",
    ".jpg",
    ".png",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# 请求间隔（秒）—— 礼貌爬取，不要给服务器太大压力
REQUEST_DELAY = 2.0

# 最大爬取页面数
MAX_PAGES = 200

OUTPUT_DIR = "paychex_products"
OUTPUT_JSON = "paychex_products.json"


# ============================================================
# 工具函数
# ============================================================

def is_allowed_url(url: str) -> bool:
    """检查 URL 是否在允许的范围内"""
    parsed = urlparse(url)

    # 必须是 paychex.com
    if parsed.netloc and "paychex.com" not in parsed.netloc:
        return False

    path = parsed.path.rstrip("/")

    # 排除特定模式
    for pattern in EXCLUDED_PATTERNS:
        if pattern in url:
            return False

    # 必须匹配允许的路径前缀
    for prefix in ALLOWED_PATH_PREFIXES:
        if path.startswith(prefix):
            return True

    return False


def clean_text(text: str) -> str:
    """清理提取的文本"""
    # 去除多余空白
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    # 去除常见的网站垃圾文本
    noise_patterns = [
        r"I'd like to speak to someone in Sales.*?General support request",
        r"Yes, I'd like to speak to sales.*?Learn more about our products",
        r"Skip to main content.*?Skip to footer site map",
        r"Great 👍.*?I'll be right here\.",
        r"If you have any questions, login to Paychex Flex.*",
        r"Cookie Settings.*",
    ]
    for pattern in noise_patterns:
        text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)

    return text.strip()


def extract_page_content(html: str, url: str) -> dict:
    """从 HTML 中提取结构化的产品内容"""
    soup = BeautifulSoup(html, "html.parser")

    # 移除不需要的元素
    for tag in soup.find_all(["script", "style", "nav", "footer", "header", "iframe"]):
        tag.decompose()
    for tag in soup.find_all(class_=re.compile(r"(cookie|chat|modal|popup|nav|menu|footer|sidebar)", re.I)):
        tag.decompose()

    # 提取标题
    title = ""
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True).replace(" | Paychex", "")

    # 提取 meta description
    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    if meta_tag:
        meta_desc = meta_tag.get("content", "")

    # 提取主要内容区域
    main_content = soup.find("main") or soup.find(id="main-content") or soup.find("article") or soup.body
    if main_content is None:
        main_content = soup

    # 提取文本
    paragraphs = []
    for element in main_content.find_all(["p", "h2", "h3", "h4", "li", "span", "div"]):
        text = element.get_text(strip=True)
        if len(text) > 30:  # 过滤太短的片段
            paragraphs.append(text)

    # 去重（网页经常有重复内容）
    seen = set()
    unique_paragraphs = []
    for p in paragraphs:
        p_hash = hashlib.md5(p.encode()).hexdigest()
        if p_hash not in seen:
            seen.add(p_hash)
            unique_paragraphs.append(p)

    content = "\n\n".join(unique_paragraphs)
    content = clean_text(content)

    # 从 URL 推断产品类别
    category = infer_category(url)

    return {
        "url": url,
        "title": title,
        "meta_description": meta_desc,
        "content": content,
        "category": category,
        "scraped_at": datetime.now().isoformat(),
    }


def infer_category(url: str) -> str:
    """根据 URL 路径推断产品类别"""
    path = urlparse(url).path.lower()
    category_map = {
        "/payroll": "Payroll Services",
        "/human-resources": "Human Resources",
        "/peo": "PEO Services",
        "/talent-management": "Talent Management",
        "/hiring": "Hiring & Recruiting",
        "/time-attendance": "Time & Attendance",
        "/employee-benefits": "Employee Benefits",
        "/retirement": "Retirement Services",
        "/group-health": "Health Insurance",
        "/business-insurance": "Business Insurance",
        "/expense-management": "Expense Management",
        "/payment-processing": "Payment Processing",
        "/funding": "Funding Solutions",
        "/tax-services": "Tax Services",
        "/startup": "Startup Services",
        "/business-solutions": "Business Solutions",
        "/industries": "Industry Solutions",
        "/integrations": "Integrations",
        "/how-paychex-works": "Platform Overview",
        "/corporate/ai": "AI Solutions",
        "/product-releases": "Product Releases",
    }
    for prefix, cat in category_map.items():
        if path.startswith(prefix):
            return cat
    return "General"


def discover_links(html: str, current_url: str) -> list[str]:
    """从页面中发现新的产品相关链接"""
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        full_url = urljoin(current_url, href)
        # 规范化
        parsed = urlparse(full_url)
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"

        if is_allowed_url(clean_url):
            links.add(clean_url)
    return list(links)


# ============================================================
# 主爬虫
# ============================================================

def crawl():
    """主爬取逻辑"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 初始化队列
    to_visit = [f"{BASE_URL}{path}" for path in SEED_URLS]
    visited = set()
    results = []

    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"🕷️  开始爬取 Paychex 产品页面...")
    print(f"   种子 URL 数量: {len(to_visit)}")
    print(f"   最大页面数: {MAX_PAGES}")
    print(f"   请求间隔: {REQUEST_DELAY}s")
    print()

    while to_visit and len(visited) < MAX_PAGES:
        url = to_visit.pop(0)

        # 规范化 URL
        parsed = urlparse(url)
        url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"

        if url in visited:
            continue

        visited.add(url)

        try:
            print(f"[{len(visited):3d}/{MAX_PAGES}] 爬取: {url}")
            response = session.get(url, timeout=15)

            if response.status_code != 200:
                print(f"         ⚠️  状态码: {response.status_code}, 跳过")
                continue

            html = response.text

            # 提取内容
            page_data = extract_page_content(html, url)

            # 跳过内容太少的页面
            if len(page_data["content"]) < 100:
                print(f"         ⚠️  内容太少 ({len(page_data['content'])} chars), 跳过")
                continue

            results.append(page_data)

            # 保存单个文件（方便调试）
            safe_name = urlparse(url).path.strip("/").replace("/", "_") or "index"
            filepath = os.path.join(OUTPUT_DIR, f"{safe_name}.txt")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"URL: {url}\n")
                f.write(f"Title: {page_data['title']}\n")
                f.write(f"Category: {page_data['category']}\n")
                f.write(f"{'='*60}\n\n")
                f.write(page_data["content"])

            print(f"         ✅  {page_data['title'][:50]}... ({len(page_data['content'])} chars)")

            # 发现新链接
            new_links = discover_links(html, url)
            for link in new_links:
                if link not in visited:
                    to_visit.append(link)

        except requests.RequestException as e:
            print(f"         ❌  请求失败: {e}")

        # 礼貌等待
        time.sleep(REQUEST_DELAY)

    # 保存 JSON 结果
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 爬取完成!")
    print(f"   总共爬取: {len(visited)} 页")
    print(f"   有效页面: {len(results)} 页")
    print(f"   JSON 输出: {OUTPUT_JSON}")
    print(f"   文本目录: {OUTPUT_DIR}/")

    # 打印分类统计
    categories = {}
    for r in results:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1
    print(f"\n📊 按类别统计:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"   {cat}: {count} 页")

    return results


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    crawl()
