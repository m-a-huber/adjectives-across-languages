from string import Template

import stanza

ADMISSIBLE_LANGS = ["en", "zh", "eu"]

NEWS_CRAWL_YEARS = {
    "en": set(range(2007, 2026)),
    "zh": set(range(2008, 2026))
    - {
        2009,
        2010,
    },
    "eu": set(
        [
            1900,
            1970,
            1989,
            1990,
            1991,
            1992,
            1993,
            1994,
            1995,
            1996,
            1997,
            1998,
            1999,
            2000,
            2001,
            2002,
            2003,
            2004,
            2005,
            2006,
            2007,
            2008,
            2009,
            2010,
            2011,
            2012,
            2013,
            2014,
            2015,
            2016,
            2017,
            2018,
            2019,
            2020,
            2021,
        ]
    ),
}


URLS = {
    "en": Template(
        "https://data.statmt.org/news-crawl/doc/en/news-docs.$year.en.filtered.gz"
    ),
    "zh": Template(
        "https://data.statmt.org/news-crawl/doc/zh/news-docs.$year.zh.filtered.gz"
    ),
    "eu": "https://www.ixa.eus/euscrawl/files/euscrawl-v1-free-jsonl.tar.bz2",
}

DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024


NON_NEWS_SOURCES_EU = {
    "bilbo-hiria",
    "sarean",
    "wikipedia",
}

PIPELINE_EN = stanza.Pipeline(
    "en",
    package="ewt",
    processors="tokenize,mwt",
    tokenize_no_ssplit=True,
    verbose=False,
)

PIPELINE_ZH = stanza.Pipeline(
    "zh-hans",
    package="gsdsimp",
    processors="tokenize",
    tokenize_no_ssplit=True,
    verbose=False,
)

PIPELINE_EU = stanza.Pipeline(
    "eu",
    package="bdt",
    processors="tokenize",
    tokenize_no_ssplit=True,
    verbose=False,
)
