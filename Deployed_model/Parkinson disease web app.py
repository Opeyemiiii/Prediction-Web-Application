# -*- coding: utf-8 -*-
"""
Created on Mon Sep 12 18:26:33 2022

@author: ALERZO
"""

import numpy as np
import pickle
import streamlit as st

#Loading the saved model of parkinson disease to variable loaded_model
loaded_model = pickle.load(open('C:/Users/ALERZO/Documents/DATASCIENCE PATH/Deployed model/trained_model.sav','rb'))


#Creating a function

def parkinson_prediction(input_data):
    

    input_data_as_numpy_array = np.asarray(input_data)

    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    prediction = loaded_model.predict(input_data_reshaped)


    if prediction == 1:
        return 'HAVE PARKINSON DISEASE'
    else:
        return 'DOES NOT HAVE PARKINSON DISEASE'
    
  


def main():
    
    
    #giveing a title
    st.title('Parkinson Prediction Web App')
    
    #getting the input data from the user
    #MDVP:Fo(Hz),MDVP:Fhi(Hz),MDVP:Flo(Hz),MDVP:Jitter(%),MDVP:Jitter(Abs),MDVP:RAP,MDVP:PPQ,Jitter:DDP,MDVP:Shimmer,MDVP:Shimmer(dB),Shimmer:APQ3,Shimmer:APQ5,MDVP:APQ,Shimmer:DDA,NHR,HNR,RPDE,DFA,spread1,spread2,D2,PPE
    
    MDVPFoHz = st.text_input('MDVPFoHz value')
    MDVPFhiHz = st.text_input('MDVPFhiHz value')
    MDVPFloHz = st.text_input('MDVPFloHz value')
    MDVPJitterpercentage = st.text_input('MDVPJitterpercentage value')
    MDVPJitterAbs = st.text_input('MDVPJitterAbs value')
    MDVPRAP = st.text_input('MDVPRAP  value')
    MDVPPPQ = st.text_input('MDVPPPQ  value')
    JitterDDP = st.text_input('JitterDDP value')
    MDVPShimmer = st.text_input('MDVPShimmer  value')
    MDVPShimmerdB = st.text_input('MDVPShimmerdB  value')
    ShimmerAPQ3 = st.text_input('ShimmerAPQ3 value')
    ShimmerAPQ5 =  st.text_input('ShimmerAPQ5 value')
    MDVPAPQ = st.text_input('MDVPAPQ value')
    ShimmerDDA = st.text_input('ShimmerDDA value')
    NHR = st.text_input('NHR value')
    HNR = st.text_input('HNR value')
    RPDE = st.text_input('RPDE value')
    DFA = st.text_input('DFA value')
    spread1 = st.text_input('spread1 value')
    spread2 = st.text_input('spread2 value')
    D2 = st.text_input('D2 value')
    PPE = st.text_input('PPE value')
    
    
    #code for prediction
    diagnosis = ''
    
    #creating a button for prediction
    if st.button('Parkinson Test Result'):
        diagnosis = parkinson_prediction([MDVPFoHz, MDVPFhiHz, MDVPFloHz, MDVPJitterpercentage, MDVPJitterAbs, 
                                          MDVPRAP, MDVPPPQ, JitterDDP, MDVPShimmer, MDVPShimmerdB, ShimmerAPQ3, ShimmerAPQ5, 
                                          MDVPAPQ, ShimmerDDA, NHR, HNR, RPDE, DFA, spread1, spread2, D2, PPE])
        
        
    st.success(diagnosis)
    
    
    
    
if __name__ == '__main__':
    main()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    