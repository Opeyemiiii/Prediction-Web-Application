# -*- coding: utf-8 -*-
"""
Created on Mon Sep 19 10:59:29 2022

@author: ALERZO
"""

import numpy as np
import pickle
import streamlit as st

Hearth_disease_model = pickle.load(open("C:/Users/ALERZO/Documents/DATASCIENCE PATH/Deployed model/Hearth_disease_svm_model.sav", 'rb'))

def Hearth_prediction(input_data):
    
    input_data_array = np.asarray(input_data)
    input_data = input_data_array.reshape(1, -1)

    prediction = Hearth_disease_model.predict(input_data)
    
    if prediction == 1:
        return 'DOES NOT HAVE A HEART DISEASE'
    else:
        return 'HAVE A HEARTH DISEASE'

    #if prediction == 0:
        #return 'There is a absence of Hearth Disease'
   # else:
       # return 'There is an presence of Hearth Disease'
    
    
def main():
    
    st.title('Hearth Disease Web Application')
    
    #Age,Sex,Chest pain type,BP,Cholesterol,FBS over 120,EKG results,Max HR,Exercise angina,ST depression,Slope of ST,Number of vessels fluro,Thallium,Heart Disease
    
    Age = st.text_input('Age Value')
    Sex = st.text_input('sex Value')
    Chest_pain_type = st.text_input('Chest_pain_type')
    Bp = st.text_input('Bp Value')
    Cholesterol = st.text_input('cholesterol Value')
    FBS = st.text_input('FBS value')
    EKG = st.text_input('EKG Value')
    Max_HR = st.text_input('Max_HR Value')
    Exercise_Angina = st.text_input('Exercise_angina value')
    St_depression = st.text_input('St_depression Value')
    St_slope = st.text_input('St_slope Value')
    Number_of_vessels = st.text_input('Number_of_vessels Value')
    Thalliun = st.text_input('Thallium Value')
    
    #Code for prediction
    diagnosis = ''
    
    #Creating the button
    if st.button('Hearth Disease Test result'):
        diagnosis = Hearth_prediction([Age, Sex, Chest_pain_type, Bp, Cholesterol, FBS, 
                                       EKG, Max_HR, Exercise_Angina, St_depression, St_slope,
                                       Number_of_vessels, Thalliun])
    
    
    st.success(diagnosis)
    

    
if __name__ == '__main__':
    main()
