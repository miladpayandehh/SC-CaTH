CORE=['ACL','EMNLP','RFC']
SITES=CORE+['NAACL','AMiner']
def years(d):
    if d=='AMiner':return list(range(2000,2006)),2006,[2007,2008,2009,2010]
    if d=='NAACL':return [2013,2015,2016,2018,2019],2021,[2022,2024,2025]
    return list(range(2015,2021)),2021,list(range(2022,2026))
