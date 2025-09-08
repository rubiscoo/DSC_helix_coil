# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 14:04:54 2023

@author: urosz
"""

from numpy import asarray,zeros

def v_cell_T(temp):
    v_c = 8.1*10**(-6)*temp+0.29984  # razstezanje platine
    return v_c

def filter_T(temps, cps, cutoff_up,cutoff_down, smer):
    temp_new = [];    cp_new = []
    for t, c in zip(temps, cps):
        if smer == "down":
            if t < cutoff_down:
                temp_new.append(t);cp_new.append(c)
        elif smer == "up":
            if t > cutoff_up:
                temp_new.append(t);cp_new.append(c)
    return (asarray(temp_new), asarray(cp_new))

"""
def Cp_h2o_V(t_dsc):
    # A=-9.1201*(10**(-8));B=1.2804*(10**(-5));C=-2.1219*(10**(-3));D=4.2143 #J/gK
    A = 1.815*(10**(-9));    B = -4.716*(10**(-7))
    C = 3.808*(10**(-5));    D = -2.700*10**(-3)
    E = 4.220
    #cp_V = A*(t_dsc**3) +B*(t_dsc**2)+ C*t_dsc + D
    cp_V = A*(t_dsc**4) + B*(t_dsc**3) + C*(t_dsc**2) + D*t_dsc + E
    return cp_V

"""
def Cp_h2o_V(t_dsc):# in  
    A = 4.21543*(10**(-10));    B = -1.42279*(10**(-7))
    C = 1.58080*(10**(-5));    D = -2.39198*10**(-3)
    E = 4.22372
    #cp_V = A*(t_dsc**3) +B*(t_dsc**2)+ C*t_dsc + D
    cp_V = A*(t_dsc**4) + B*(t_dsc**3) + C*(t_dsc**2) + D*t_dsc + E
    return cp_V

#4.21543E-10x4 - 1.42279E-07x3 + 1.58080E-05x2 - 2.39198E-03x + 4.22372E
def HH_baseline(t_dsc, n, ak_sc_cor, bb_cor):
    # Juergen-Hinz polinomi
    aa = {"G":	(83.4,	-0.22,	-0.0003,	0.01), #J/(molK)
          "A":	(204.3,	-0.99,	0.0078,	-0.24),
          "Y":	(336.7,	0.26,	-0.0044,	0.08),
          "K":	(360.6,	-0.26,	0.0148,	-0.27),
          "backbone": (-15.3,	1.02,	-0.0009,	-0.24),
          "AAKAA_sc": (1177.8,	-4.22,	0.046,	-0.000123),
          "CN_terminus": (-148.4, 4.77, -0.0644, 3.68*10**(-4)),
          "N_ter": (181.6, -0.5582, 8.569*10**(-4), -4.295*10**(-6)),
          "C_ter": (-30.1, 1.197, -2.033*10**(-3), 1.881*10**(-6)),
          "backbone_NaCl_tr": (24.1, 	1.02,	-0.0009,	-0.24),#transfer NaCl pri 298.15K
          "A_NaCl_tr": (-16.6, -0.99,	0.0078,	-0.24)} #transfer NaCl pri 298.15K

    T_tr=25
    t_dsc = asarray(t_dsc)
    cp_U = zeros(len(list(t_dsc)))

    # AAKAA
    #AAKAA_sc = ((aa["AAKAA_sc"][0]+ak_sc_cor) + aa["AAKAA_sc"][1] *t_dsc + aa["AAKAA_sc"][2]*t_dsc**2 + (aa["AAKAA_sc"][3])*t_dsc**3)
    AAKAA_sc = 4*((aa["A"][0]+ak_sc_cor) + aa["A"][1] *t_dsc + aa["A"][2]*t_dsc**2 + (aa["A"][3]/(10**4))*t_dsc**3)
    AAKAA_sc += ((aa["K"][0]) + aa["K"][1] *t_dsc + aa["K"][2]*t_dsc**2 + (aa["K"][3]/(10**4))*t_dsc**3)


    GY = ((aa["G"][0]) + aa["G"][1]*t_dsc + aa["G"][2] * t_dsc**2 + (aa["G"][3]/(10**4))*t_dsc**3)
    GY += ((aa["Y"][0]) + aa["Y"][1]*t_dsc + aa["Y"][2]* t_dsc**2 + (aa["Y"][3]/(10**4))*t_dsc**3)

    backbone = ((aa["backbone"][0]+bb_cor) + aa["backbone"][1]*t_dsc + aa["backbone"][2]*(t_dsc**2) + (aa["backbone"][3]/(10**4))*(t_dsc**3))

    #NC_konca = ((aa["C_ter"][0]) + aa["C_ter"][1]*t_dsc + aa["C_ter"][2]*(t_dsc**2) + (aa["C_ter"][3])*(t_dsc**3))
    #NC_konca += ((aa["N_ter"][0])+ aa["N_ter"][1]*t_dsc + aa["N_ter"][2]*(t_dsc**2) + (aa["N_ter"][3])*(t_dsc**3))
    NC_konca = ((aa["CN_terminus"][0]) + aa["CN_terminus"][1]*t_dsc + aa["CN_terminus"][2]*(t_dsc**2) + (aa["CN_terminus"][3])*(t_dsc**3))

    
    #transfer A in backbone v 1M NaCl (Bhat Ahluwalia Journal of Phys. Chem 1985)
    # molarnost= -2.561e-06*(t_dsc**2) - 1.917e-4*t_dsc + 9.849e-01
    
    # AAKAA_sc += (4/molarnost)*(aa["A_NaCl_tr"][0] + aa["A_NaCl_tr"][1] *(t_dsc-T_tr) + aa["A_NaCl_tr"][2]*(t_dsc-T_tr)**2 + (aa["A_NaCl_tr"][3]/(10**4))*(t_dsc-T_tr)**3)
    # backbone += (1/molarnost)*(aa["backbone_NaCl_tr"][0] + aa["backbone_NaCl_tr"][1] *(t_dsc-T_tr) + aa["backbone_NaCl_tr"][2]*(t_dsc-T_tr)**2 + (aa["backbone_NaCl_tr"][3]/(10**4))*(t_dsc-T_tr)**3)
    
    cp_U =  n*(5*backbone + AAKAA_sc)+GY + 2*backbone + NC_konca 
    cp_U = cp_U.flatten()/1000 # kJ/(molK)   # 0.239*
    

    return (cp_U, (5*backbone + AAKAA_sc)/1000, backbone/1000)

def HH_PSV(t_dsc, seq):
    # Juergen-Hinz polinomi
    aa = {"A": (18.0, 0.013, -0.96), # [cm**3 / mol] - [ml/mol]
          "Y": (81.2, 0.068, 0.49),
          "K": (63.9, 0.016, 3.53), 
          "backbone": (35.5, 0.038, -1.67),
          "NC_term_charged": (37.5, 0.090, -5.34),
          "AcAmid": (54.762, 0.0493),
          "H+": (-5.5, -0.008, -3.4/2),
          "A_NaCl_tr": (-0.57, 0.013, -0.96),
          "backbone_NaCl_tr":(1.8, 0.013, -0.96)}  # H+ iz Hackel, Hinz, Hedwig, Biophyiscal chemistry 1999 Partial molarvolumes of proteins: amino acid side-chain contributions derived from the partial molar volumes of some tripeptides over the temperature range 10–90 °C

    V_unfold = zeros((len(t_dsc)))
    for r in seq:
        if r == "G":
            V_unfold += (aa["H+"][0] + aa["H+"][1]*t_dsc +(aa["H+"][2]/(10**4))*(t_dsc**2))
            pass
        else:
            V_unfold += (aa[r][0] + aa[r][1]*t_dsc +(aa[r][2]/(10**4))*(t_dsc**2))
            #V_unfold += (aa["H+"][0] + aa["H+"][1]*t_dsc +(aa["H+"][2]/(10**4))*(t_dsc**2))
    
    # backbone
    V_unfold += (len(seq))*(aa["backbone"][0] + aa["backbone"][1]*t_dsc + (aa["backbone"][2]/(10**4))*(t_dsc**2))
    #V_unfold -= (len(seq))*(aa["H+"][0] + aa["H+"][1] *(t_dsc-25) + (aa["H+"][2]/(10**4))*((t_dsc-25)**2))

    # V_unfold += (aa["NC_term_charged"][0] + aa["NC_term_charged"][1]*t_dsc + (aa["NC_term_charged"][2]/(10**4))*(t_dsc**2))
    # V_unfold -= (aa["H+"][0] + aa["H+"][1]*(t_dsc-25) + (aa["H+"][2]/(10**4))*((t_dsc-25)**2))
    
    # T_tr=25
    # molarnost= -2.561e-06*(t_dsc**2) - 1.917e-4*t_dsc + 9.849e-01
    # #transfer ch3 in backbone v 1m NaCl
    # V_unfold += (1/molarnost)*(seq.count("A"))*(aa["A_NaCl_tr"][0] + aa["A_NaCl_tr"][1]*(t_dsc-T_tr) + (aa["A_NaCl_tr"][2]/(10**4))*(t_dsc-T_tr)**2)
    # V_unfold += (1/molarnost)*(len(seq)-1)*(aa["backbone_NaCl_tr"][0] + aa["backbone_NaCl_tr"][1]*(t_dsc-T_tr) + (aa["backbone_NaCl_tr"][2]/(10**4))*(t_dsc-T_tr)**2)

    # podatki za acetamid iz Makhatadze et.al. Partial Molar Volumes of Polypeptides and Their Constituent Groups in Aqueous Solution over a Broad Temperature Range. Biopolymers 1990
    V_unfold += (aa["AcAmid"][0] + aa["AcAmid"][1]*t_dsc)
    return V_unfold

def k_in_buff(t,o):
    buff= (-1.628e-07, 6.876e-05, -1.166e-02, 1.026, -51.31, 1.497e+03, -4.975e+04)
    k_d2o=(-2.70e-12, 1.11e-09, -1.81e-07, 1.51e-05, -6.08e-04, 1.00e-02, 8.98e-01)
    
    buff_izr=buff[0]*t**6+buff[1]*t**5+buff[2]*t**4+buff[3]*t**3+buff[4]*t**2+buff[5]*t**1+buff[6]
    k_izr=k_d2o[0]*t**6+k_d2o[1]*t**5+k_d2o[2]*t**4+k_d2o[3]*t**3+k_d2o[4]*t**2+k_d2o[5]*t**1+k_d2o[6]
    if o==1:
        return (k_izr,buff_izr)
    else:
        return (1,buff_izr)
    
def filter_T_cut(temps, cps, T_cut, smer):
    temp_new = [];    cp_new = []
    for t, c in zip(temps, cps):
        if smer == "down":
            if t > T_cut:
                temp_new.append(t);cp_new.append(c)
        elif smer == "up":
            if t > T_cut:
                temp_new.append(t);cp_new.append(c)
    return (asarray(temp_new), asarray(cp_new))


def Privalov_baseline(t_dsc,seq):
    #Juergen-Hinz polinomi
    aa_p={"G":	(83.74,	-0.238, 0,	     0),
          "A":	(177.58,	-0.4302,	0,	     0),
          "Y":	(312.36,	-0.4985,	0.003528,0),
          "K":	(310.37,	-0.6321,	0.004221,0), #y = 1.38E-04x2 + 9.83E-02x + 3.29E+02
          "backbone":(1.2731	,0.6132,	-0.0029,0), #y = -2.86E-03x2 + 6.13E-01x + 1.27E+00
          "CN_terminus":(151.1,	 0.6921,	-0.001896,0),
          "N_ter":(181.6,-0.5582,8.569*10**(-4),-4.295*10**(-6)),
          "C_ter":(-30.1,1.197,-2.033*10**(-3),1.881*10**(-6))}
    
    cp_U = zeros((len(t_dsc)))
    for r in seq:
        cp_U += (aa_p[r][0] + aa_p[r][1]*t_dsc + aa_p[r][2]*t_dsc**2)

    cp_U += (len(seq))*(aa_p["backbone"][0] + aa_p["backbone"][1]*t_dsc + aa_p["backbone"][2]*(t_dsc**2))
    cp_U += (aa_p["C_ter"][0] + aa_p["C_ter"][1]*t_dsc + aa_p["C_ter"][2]*(t_dsc**2) + (aa_p["C_ter"][3])*(t_dsc**3))
    cp_U += (aa_p["N_ter"][0] + aa_p["N_ter"][1]*t_dsc + aa_p["N_ter"][2]*(t_dsc**2) + (aa_p["N_ter"][3])*(t_dsc**3))
    #cp_U += (aa["CN_terminus"][0]) + aa["CN_terminus"][1]*t_dsc + aa["CN_terminus"][2]*(t_dsc**2) + (aa["CN_terminus"][3])*(t_dsc**3)

    cp_U = cp_U.flatten()/1000 #0.239
    
    return cp_U

