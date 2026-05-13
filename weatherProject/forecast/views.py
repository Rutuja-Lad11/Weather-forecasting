from django.shortcuts import render
import requests
import pandas as pd
import numpy as np
import joblib

from datetime import datetime, timedelta
import pytz


# =====================================================
# API CONFIG
# =====================================================

API_KEY = '0666ee630c3bffc550f02c7e67351993'

BASE_URL = 'https://api.openweathermap.org/data/2.5/'


# =====================================================
# LOAD TRAINED MODELS
# =====================================================

rain_model = joblib.load("rain_model.pkl")

temp_model = joblib.load("temp_model.pkl")

hum_model = joblib.load("humidity_model.pkl")


# =====================================================
# FETCH WEATHER FROM API
# =====================================================

def get_current_weather(city):

    url = f"{BASE_URL}weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url)

    data = response.json()

    return {

        'city': data['name'],

        'current_temp': round(data['main']['temp']),

        'feels_like': round(data['main']['feels_like']),

        'temp_min': round(data['main']['temp_min']),

        'temp_max': round(data['main']['temp_max']),

        'humidity': round(data['main']['humidity']),

        'description': data['weather'][0]['description'],

        'country': data['sys']['country'],

        'pressure': data['main']['pressure'],

        'wind_speed': data['wind']['speed'],

        'clouds': data['clouds']['all'],

        'visibility': data.get('visibility', 0)
    }


# =====================================================
# MAIN WEATHER VIEW
# =====================================================

def weather_view(request):

    if request.method == 'POST':

        city = request.POST.get('city')

        current_weather = get_current_weather(city)

        today = datetime.now()


        # =====================================================
        # RAIN PREDICTION
        # =====================================================

        current_df = pd.DataFrame([{

            'temp_min': current_weather['temp_min'],

            'temp_max': current_weather['temp_max'],

            'temp_avg': current_weather['current_temp'],

            'humidity_avg': current_weather['humidity'],

            'pressure_avg': current_weather['pressure'],

            'day_of_week': today.weekday(),

            'month': today.month,

            'day_of_year': today.timetuple().tm_yday

        }])

        rain_prediction = rain_model.predict(current_df)[0]


        # =====================================================
        # TEMPERATURE PREDICTION
        # =====================================================

        temp_features = np.array([[

            current_weather['temp_min'],

            current_weather['temp_max'],

            current_weather['current_temp'],

            current_weather['humidity'],

            current_weather['pressure'],

            today.weekday(),

            today.month,

            today.timetuple().tm_yday

        ]])

        future_temp = []

        for _ in range(5):

            next_temp = temp_model.predict(temp_features)[0]

            future_temp.append(next_temp)

            # update current temperature
            temp_features[0][2] = next_temp


        # =====================================================
        # HUMIDITY PREDICTION
        # =====================================================

        hum_features = np.array([[

            current_weather['temp_min'],

            current_weather['temp_max'],

            current_weather['current_temp'],

            current_weather['humidity'],

            current_weather['pressure'],

            today.weekday(),

            today.month,

            today.timetuple().tm_yday

        ]])

        future_humidity = []

        for _ in range(5):

            next_hum = hum_model.predict(hum_features)[0]

            future_humidity.append(next_hum)

            # update humidity
            hum_features[0][3] = next_hum


        # =====================================================
        # TIME CALCULATION
        # =====================================================

        timezone = pytz.timezone('Asia/Karachi')

        now = datetime.now(timezone)

        future_times = [

            (now + timedelta(hours=i + 1)).strftime("%H:%M")

            for i in range(5)
        ]


        # =====================================================
        # UNPACK VALUES
        # =====================================================

        time1, time2, time3, time4, time5 = future_times

        temp1, temp2, temp3, temp4, temp5 = future_temp

        hum1, hum2, hum3, hum4, hum5 = future_humidity


        # =====================================================
        # CONTEXT
        # =====================================================

        context = {

            'location': city,

            'current_temp': current_weather['current_temp'],

            'MinTemp': current_weather['temp_min'],

            'MaxTemp': current_weather['temp_max'],

            'feels_like': current_weather['feels_like'],

            'humidity': current_weather['humidity'],

            'clouds': current_weather['clouds'],

            'description': current_weather['description'],

            'city': current_weather['city'],

            'country': current_weather['country'],

            'date': datetime.now().strftime("%B %d, %Y"),

            'wind': current_weather['wind_speed'],

            'pressure': current_weather['pressure'],

            'visibility': current_weather['visibility'],

            'time1': time1,
            'time2': time2,
            'time3': time3,
            'time4': time4,
            'time5': time5,

            'temp1': round(temp1, 1),
            'temp2': round(temp2, 1),
            'temp3': round(temp3, 1),
            'temp4': round(temp4, 1),
            'temp5': round(temp5, 1),

            'hum1': round(hum1, 1),
            'hum2': round(hum2, 1),
            'hum3': round(hum3, 1),
            'hum4': round(hum4, 1),
            'hum5': round(hum5, 1),

            'rain': rain_prediction
        }

        return render(request, 'weather.html', context)


    return render(request, 'weather.html')