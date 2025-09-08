# -*- coding: utf-8 -*-
"""
Created on Thu Nov 30 13:11:35 2023

@author: urosz
"""
###### funkcije za DSC fitting program


import numpy as np
import re

import pytensor.tensor as at


def extract_powers(term):
    ###Extract powers of v and w from a term.
    v_power, w_power = 0, 0
    v_match = re.search(r'v\*\*(\d+)', term)
    w_match = re.search(r'w\*\*(\d+)', term)
    if v_match:
        v_power = int(v_match.group(1))
    if w_match:
        w_power = int(w_match.group(1))
    # If there's a v or w without power, assign power as 1
    if 'v' in term and v_power == 0:
        v_power = 1
    if 'w' in term and w_power == 0:
        w_power = 1
    return v_power, w_power

def extract_coefficient(term):
    ###Extract coefficient from a term.
    # Checking for terms that start with 'v' or 'w' without any numeral in front
    if term.startswith('v') or term.startswith('w'):
        return 1
    match = re.search(r'(\d+)\*', term)
    if match:
        return int(match.group(1))
    return 1


def dh_matrices(v_Pow_max,w_Pow_max): #RETURNS matrices to calculate contribution of each P term
    matrix_dh1 = at.zeros((v_Pow_max+1 ,w_Pow_max+1), dtype=int)
    
    for vv in range(v_Pow_max+1):
        for ww in range(w_Pow_max+1):
            # matrix_dh1[vv,ww] = ww
            matrix_dh1 = at.set_subtensor(matrix_dh1[vv,ww], ww)
     
    #CONTRIBUTIONS of EACH TERM in POLYNOMIAL
    M_dH1=matrix_dh1.transpose().flatten()

    return M_dH1

def dh_matrices_numpy(v_Pow_max,w_Pow_max): #RETURNS matrices to calculate contribution of each P term
    matrix_dh1 = np.zeros((v_Pow_max+1 ,w_Pow_max+1), dtype=int)
    
    for vv in range(v_Pow_max+1):
        for ww in range(w_Pow_max+1):
            matrix_dh1[vv,ww] = ww
            # at.set_subtensor(matrix_dh1[vv,ww], int(ww))
     
    #CONTRIBUTIONS of EACH TERM in POLYNOMIAL
    M_dH1=matrix_dh1.transpose().flatten()

    return M_dH1


#POLYNOMIAL to MATRIX REPRESENTATION
def polynomial_to_matrix(poly,v_Pow_max,w_Pow_max):
    """Convert polynomial string to matrix of coefficients."""
    terms = poly.split('+')
    max_v_power, max_w_power = v_Pow_max,w_Pow_max

    matrix = at.zeros((max_v_power + 1,max_w_power + 1), dtype=int)

    for term in terms:
        term=term.replace(" ","")
        v_power, w_power = extract_powers(term)
        coefficient = extract_coefficient(term)

        if v_power==0 and w_power==0:
            #matrix[v_power,w_power] = int(term)
            matrix= at.set_subtensor(matrix[v_power,w_power],int(term))
        else:
            matrix= at.set_subtensor(matrix[v_power,w_power],coefficient)
    
    return matrix

def polynomial_to_matrix_numpy(poly,v_Pow_max,w_Pow_max):
    #Polynomial string to matrix of coefficients.
    terms = poly.split('+')
    max_v_power, max_w_power = v_Pow_max,w_Pow_max

    # matrix = np.zeros((max_v_power + 1,max_w_power + 1), dtype=int)
    matrix = np.zeros((max_v_power + 1,max_w_power + 1), dtype=int)

    for term in terms:
        term=term.replace(" ","")
        v_power, w_power = extract_powers(term)
        coefficient = extract_coefficient(term)

        if v_power==0 and w_power==0:
            matrix[v_power,w_power] = int(term)
            # at.set_subtensor(matrix[v_power,w_power], int(term))
        else:
            matrix[v_power,w_power] = coefficient
            # at.set_subtensor(matrix[v_power,w_power], int(coefficient))
    return matrix


def matrix_vw(v,w,v_pow_max,w_pow_max):
    ###        w_j**k                 ###
    w_powers = np.arange(w_pow_max + 1)
    # w_pow = np.power(w[:, None], w_powers)
    w_pow = at.power(w[:, None], w_powers)
    
    ###         v**i                  ###
    v_powers = np.arange(v_pow_max + 1)
    # v_pow = np.power(v, v_powers)
    v_pow = at.power(v, v_powers)   
       
    ###     (v**i)*(w_j)**k           ###
    wv = v_pow[:,None,None]*w_pow
    
    # return wv.transpose(1, 2, 0).reshape(len(w), -1)
    return wv.transpose(1, 2, 0).reshape(shape=(w.shape[0], -1))

def matrix_vw_numpy(v,w,v_pow_max,w_pow_max):

    """        w_j**k                 """
    w_powers = np.arange(w_pow_max + 1)
    w_pow = np.power(w[:, None], w_powers)
    
    """         v**i                  """
    v_powers = np.arange(v_pow_max + 1)
    v_pow = np.power(v, v_powers)   
       
    """     (v**i)*(w_j)**k           """
    wv = v_pow[:,None,None]*w_pow
    
    return wv.transpose(1, 2, 0).reshape(len(w), -1)


def vw_powers(v_st,w_st,n): #DIKROIČNI MODEL
    h1,h2,c=0,0,0

    if (v_st==2 or v_st==3 or v_st==4 or v_st==5) and w_st>0: #enojni heliks
        if w_st >3:
            h2= (w_st + 3) - 6
        else:
            h2 =0
        h1 = (w_st + 3) - h2
    else:
        h1=0
        h2=0
                
    c = (n+1) - (h1+h2)
        
    return (h1,h2,c)# potence (Y,X,v,w)
