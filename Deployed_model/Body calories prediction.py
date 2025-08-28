# -*- coding: utf-8 -*-
"""
Created on Wed Mar  8 09:05:34 2023

@author: fahd
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

### The project comprise of two data set which we will load them in and concat them 

calories = pd.read_csv("C:/Users/fahd/Documents/DATASCIENCE PATH/calories.csv")
exercise = pd.read_csv("C:/Users/fahd/Documents/DATASCIENCE PATH/exercise.csv")

##Checking what this dataset contains
print(calories.head())
print(exercise.head())


print(calories.shape)
print(exercise.shape)


#Both have row of 15000 now which is equal row based on the user idupnext is concatinating

data = pd.concat([exercise, calories['Calories']], axis = 1)


print(exercise.shape)
print(data.shape)

#Checking for nulls

print(data.isnull().sum())

#There are no nulls in this data we can procee

#Numeric value : Age, Height, Weight, Duration, HeartRate, Body_Temp, Calorise

#Discreet Value : Gender


#Data Analytics


sns.set()

#Count bar plot for the age
sns.countplot(data['Gender'])
plt.show()

#Distribution plot for age
sns.displot(data['Age'])
plt.show()


#Distribution plot for Height
sns.displot(data['Height'])
plt.show()

#Distribution plot for Weight
sns.displot(data['Weight'])
plt.show()


#Distribution plot for Duration
sns.displot(data['Duration'])
plt.show()


#Distribution plot for Heart_Rate
sns.displot(data['Heart_Rate'])
plt.show()

#Distribution plot for Body_Temp
sns.displot(data['Body_Temp'])
plt.show()

#Let check the correlation chart

correlation = data.corr()

plt.figure( figsize = (9,8))
sns.heatmap(correlation, cbar = True, square= True, cmap= 'Blues', fmt= '.1f', annot= True, annot_kws= {'size' : 8})

print(data.describe())

#Repalcing the discreet value so that we can have a numeric value for machine learning prediction

print(data['Gender'].value_counts())

data.replace({"Gender": {'male' : 0, 'female' : 1}}, inplace = True)


#Splitting the data

x = data.drop(columns = ['User_ID', 'Calories'], axis = 1)
y = data['Calories']


#Using standardization
scaler = StandardScaler()
x = scaler.fit_transform(x)
print(x.std())

#plit data into train and test

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2, random_state= 2)

print(x_train.shape, x_test.shape)

#loading the model

model = XGBRegressor()

model.fit(x_train, y_train)

#Bulding a predictive system

def model_evaluator(evaluator, feature, label):
  prediction = model.predict(feature)

  print(f'r2_score : {r2_score(prediction, label)}')
  print(f'mean_absolute_error : {mean_absolute_error(prediction, label)}')

model_evaluator(model, x_train, y_train)
model_evaluator(model, x_test, y_test)


input_data = (0, 70, 189.0, 96.0, 24.0, 113.0, 40.9
              
              
              
              
              )
data_as_array = np.asarray(input_data)
re_shaped_data = data_as_array.reshape(1, -1)
std_data = scaler.transform(re_shaped_data)


prediction = model.predict(std_data)
print(prediction)







