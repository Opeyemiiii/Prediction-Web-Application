# -*- coding: utf-8 -*-
"""
Created on Tue Mar  7 15:06:08 2023

@author: fahd
"""

#Importing the dependecies
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score



#Importing the data
data = pd.read_csv("C:/Users/fahd/Documents/DATASCIENCE PATH/diabetes.csv")

#This data contains various parameter of people who have diabetics or not
#This data contains data for only female

#Checking the parameters in this data

print(data.head(5))

print(data.shape)

print(data.info())

print(data['Outcome'].value_counts())

#non diabetics = 0
#Diabetics = 1


#getting the statistical measures of the data

print(data.describe())


#Mean value

print(data.groupby('Outcome').mean())

#loading the dataframe to the x and y variables for splitting process

x = data.drop(columns = 'Outcome', axis = 1)
y = data['Outcome']

print(x.shape, y.shape)


#Data preprocessing
#Standardizing the data

scaler = StandardScaler()
x = scaler.fit_transform(x)
print(x.std())


#Splitting the data into training data and testing data

x_train, x_test, y_train, y_test = train_test_split(x, y, stratify= y, test_size = 0.2, random_state= 2 )

print(x_train.shape, y_train.shape)


#Training the model

model = SVC(kernel = 'linear')
model.fit(x_train, y_train)

#Building a predictive system
def model_evaluator(evaluator, feature, label):
  prediction = model.predict(feature)
  
  print(f'accuracy score : {accuracy_score(prediction, label)}')
  print(f'precision_score : {precision_score(prediction, label, average = "weighted")}')
  print(f'recall_score : {recall_score(prediction, label, average = "weighted")}')

model_evaluator(model, x_train, y_train)
model_evaluator(model, x_test, y_test)


input_data = (4, 110, 92, 0, 0, 37.6, 0.191, 30) #giving an input data
numpy_array = np.asanyarray(input_data) #making input data array
reshaped = numpy_array.reshape(1, -1) #reshaping the array
std = scaler.transform(reshaped)

prediction = model.predict(std)

if prediction == 0:
  print('Patient is not Diabetics')
else:
  print('Patient is Diabetics')


#Saving the trained model
import pickle

filename = 'train_model_diabetics.sav'
pickle.dump(model, open(filename, 'wb'))

scalername = 'DiabeticsSS.sav'
pickle.dump(scaler, open(scalername, 'wb'))

loaded_scaler = pickle.load(open('DiabeticsSS.sav', 'rb'))

#Loading the saved model

loaded_model = pickle.load(open('train_model_diabetics.sav', 'rb'))

input_data = (4, 110, 92, 0, 0, 37.6, 0.191, 30) #giving an input data
numpy_array = np.asanyarray(input_data) #making input data array
reshaped = numpy_array.reshape(1, -1) #reshaping the array
std = loaded_scaler.transform(reshaped)

predictions = loaded_model.predict(std)

if predictions == 0:
  print('Patient is not Diabetics')
else:
  print('Patient is Diabetics')





