# -*- coding: utf-8 -*-
"""
Created on Fri Mar 10 15:22:26 2023

@author: fahd
"""

import pandas as pd
import numpy as np
import streamlit as st
import pickle as pk
from sklearn.preprocessing import StandardScaler

diabetics_model = pk.load(open("C:/Users/fahd/Documents/DATASCIENCE PATH/Deployed model/train_model_diabetics.sav", 'rb'))
scaler = pk.load(open("C:/Users/fahd/Documents/DATASCIENCE PATH/Deployed model/DiabeticsSS.sav", 'rb'))

def input_model(input_data):
    numpy_array = np.asarray(input_data) #making input data array
    
    reshaped = numpy_array.reshape(1, -1) #reshaping the array
    
    std = scaler.transform(reshaped)

    prediction = diabetics_model.predict(std)
    
    if prediction == 0:
      return'patient is not diabetics'
    else:
      return 'patient is diabetics'




def main():
    
    #Giving the title
    st.title('diabetics disease web app')
    
    #creating the input data inteface
    Pregnancies = st.text_input('Pregnancies input')
    Glucose = st.text_input('Glucose input')
    BloodPressure = st.text_input('BloodPressure input')
    SkinThickness = st.text_input('SkinThickness input')
    Insulin = st.text_input('Insulin input')
    BMI = st.text_input('BMI input')
    DiabetesPedigreeFunction = st.text_input('DiabetesPedigreeFunction input')
    Age = st.text_input('Age input')
    
    
    #code for prediction
    diagnosis = ''
    
    #Creating the button
    if st.button('diabetics test result'):
       diagnosis = input_model([Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                                BMI, DiabetesPedigreeFunction, Age])
    
    
    st.success(diagnosis)
    
    
if __name__ == '__main__':
    main()
    
    
    
    
    
    
    































