import requests, json
from dotenv import load_dotenv; load_dotenv(".env")
W = {"S2_event": ("2021-08-16T05:20:31Z","2021-08-16T09:20:31Z"),
     "S1_event": ("2021-08-18T00:31:45Z","2021-08-18T04:31:45Z")}
aoi = "POLYGON((22.9 38.6,23.6 38.6,23.6 39.05,22.9 39.05,22.9 38.6))"
for k,(a,b) in W.items():
    q = (f"Collection/Name eq 'SENTINEL-3' and OData.CSC.Intersects(area=geography'SRID=4326;{aoi}') "
         f"and ContentDate/Start ge {a[:-1]}.000Z and ContentDate/Start le {b[:-1]}.000Z")
    r = requests.get("https://catalogue.dataspace.copernicus.eu/odata/v1/Products",
                     params={"$filter": q, "$top": 200, "$orderby":"ContentDate/Start"}, timeout=60).json()
    names = sorted({(p["ContentDate"]["Start"][:19], p["Name"][:15]) for p in r.get("value",[])})
    print(k, len(r.get("value",[])), "products")
    for n in names: print("  ", n)
from eumetsearch import EUMDownloader, products_list
d = EUMDownloader(product_id=products_list["MSG-SEVIRI-L1-HRY"]["product_id"], output_dir="/tmp/x")
for k,(a,b) in W.items():
    r = d.search(start_time=a[:-1], end_time=b[:-1], bounding_box=[39.05,38.6,22.9,23.6])
    print(k, "MSG count", r["count"], [p for p in r["products"]][:2], "...")
