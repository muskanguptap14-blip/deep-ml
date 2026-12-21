def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    return sum(abs(f-a)**2 for f, a in zip(forecast, actual))/len(actual)
    
