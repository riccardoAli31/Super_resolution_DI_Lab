def print_metadata(src):
    print("Driver:", src.driver)
    print("Size:", src.width, "×", src.height)
    print("Bands:", src.count)
    print("Dtypes:", src.dtypes)
    print("CRS:", src.crs)
    print("Bounds:", src.bounds)
    print("Resolution:", src.res)
    print("Nodata:", src.nodata)
    print("Global tags:", src.tags())
    print("Transform:", src.transform)
    for i in range(1, src.count+1):
        print(f" Band {i} tags:", src.tags(i))