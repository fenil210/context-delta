import sys,re,urllib.request
ids=sys.argv[1]
x=urllib.request.urlopen(f"https://export.arxiv.org/api/query?id_list={ids}&max_results=100",timeout=60).read().decode()
for e in x.split('<entry>')[1:]:
    m=re.search(r'<id>https?://arxiv.org/abs/([^<]+)</id>',e); t=re.search(r'<title>(.*?)</title>',e,re.S)
    print(m.group(1) if m else '?', '|', ' '.join(t.group(1).split()) if t else '?')
