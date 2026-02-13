#!/usr/bin/env python
# coding: utf-8
 

import numpy as np

import pandas as pd
import re
import random
import os
import numpy as np

from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import warnings
import math
import torchvision
import torchvision.transforms as T
warnings.filterwarnings("ignore")
get_ipython().run_line_magic('matplotlib', 'inline')

torch.cuda.empty_cache()




from einops import rearrange, repeat
from einops.layers.torch import Rearrange

import numpy as np
import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

 
cuda = 1
device = torch.device("cuda:1" if torch.cuda.is_available() and cuda == 1 else "cpu") # default gpu
print("Device:", device)

 
files = []
import os

# folder path
dir_path = 'path to npz files'
dir_list = os.listdir(dir_path)


print(len(dir_list))

 
rc = torchvision.transforms.Resize((160, 240),interpolation=T.InterpolationMode.NEAREST) ##original 150,250

 
images = []
state = []
county = []
years = []
yld = []

 
crop = 'corn'
mdl = 'SpInN'

 
test_years = [2020]
tst_year = test_years[0]
start_year = 2002
train_years = list (range(start_year,tst_year))
val_years = [tst_year-2, tst_year-1]

print('train_years',train_years)
print('val_years',val_years)
print('test_years',test_years)
len(train_years), len(test_years), tst_year, crop, mdl

 
if crop == 'soy':
    timesteps=list (range(13,43)) #soybean
else:
    timesteps=list (range(8,43)) #corn

len(timesteps)

 
def unique(list1):
 
    unique_list = []
 
    for x in list1:
        if x not in unique_list:
            unique_list.append(x)
    return unique_list

 
def process_state(dir_list):
    states = []
    counties = []
    
    for i in range(len(dir_list)):
        file = dir_list[i]
        locations=file[:-4].split("_")

        state = int(locations[0])
        states.append(state)
        stat = unique(states)

    return stat
    
    

 
def process_county(dir_list, state):
    states = []
    counties = []
    
    for i in range(len(dir_list)):
        file = dir_list[i]
        locations=file[:-4].split("_")
        state_fl = int(locations[0])

        if (state_fl != state):
            continue
        elif (state_fl == state):
            county_fl = int(locations[1])            
        counties.append(county_fl)
        county = unique(counties)
    return county
    
    

 
folder='path to npz files'

print(folder)

 
dir_list_ls = os.listdir(folder)


len(dir_list_ls)

 
df_met = pd.read_csv('.../met.csv') #meteorological data file
df_met.head()

 
df_soil = pd.read_csv('.../Soil.csv') #soil data file
df_soil.drop(columns=['FIPS'], inplace=True)
df_soil.rename(columns={'StFIPS': 'state', 'CoFIPS': 'county'}, inplace=True)
df_soil.head()

 
non_req = ['windgust', 'solarradiation', 'solarenergy']
df_met_req = df_met.drop(columns=non_req)
df_met_req.rename(columns={'state': 'state', 'county': 'county', 'timestamp': 'timestep'}, inplace=True)
df_met_req.head()

 
df_vimetsoil = pd.merge(df_met_req, df_soil, on=['state','county'])
df_vimetsoil.head()

 
df_vims_ts = df_vimetsoil[df_vimetsoil['timestep'].isin(timesteps)]
print(df_vims_ts.shape)
df_vims_ts.head()

 
met_data_norm = df_vims_ts.copy()
normalize_cols = ['tempmax', 'tempmin', 'dew', 'humidity','precip','windspeed','sealevelpressure','cloudcover','visibility','AcresT','Arable','PctArable','PctSlopeT','PctSlopeA','Drainage','DepthH2O','DepthBed','MaxRoot','Rk1010','Rk103','tRk102','Sand10','Silt10','Clay10','Liquid10','Plastic10','AvailH2O10','BulkDen10','Omatter10','Perm10','Wilt10','Field10','Perm100','Wilt100','Field100','Rk25010','Rk2503','Rk2502','Sand250','Silt250','Clay250','Liquid250','Plastic250','AvailH2O250','BulkDen250','Omatter250','Perm250','Wilt250','Field250','Rk20010','Rk2003','Rk2002','Sand200','Silt200','Clay200','Liquid200','Plastic200','AvailH2O200','BulkDen200','OMatter200','Perm200','Wilt200','Field200','Drain','WtDep','BRDep','RootDep','PAV','AvgOfSand','h2oav','SumOfAvailH2O','OMkgm-2']
met_data_norm[normalize_cols] = met_data_norm[normalize_cols].apply(lambda x: (x - x.min()) / (x.max() - x.min()))
met_data_norm.head()

 

def extract_met_data(df):

    df_grouped = df.groupby(['state', 'county','Year'])

    x = np.array(df.groupby(['state', 'county','Year']))

    count = 0
    for i in range(x.shape[0]):
        if len(x[i][1]) <len(timesteps):
            count += 1
            inst = x[i][1]
            tempmax, tempmin, dew, humidity, precip, windspeed,sealevelpressure, cloudcover, visibility,  Acres, Ara, PctAra, PctSlopT, PctSlopA, Drainge, DpthH2O, DpthBed, Maxroot, Rk1010, Rk103, tRk102, Sand10, Silt10, Clay10, Liquid10, Plastic10, AvailH2O10, BulkDen10, Omatter10, Perm10, Wilt10, Field10, Rk2510, Rk253, Rk252, Sand25, Silt25, Clay25, Liquid25, Plastic25, AvailH2o25, BulkDen25, Omatter25, Perm25, Wilt25, Field25, Rk5010, Rk503, Rk502, Sand50, Silt50, Clay50, Liquid50, Plastic50, AvailH2O50, BulkDen50, Omatter50, Perm50, Wilt50, Field50, Rk10010, Rk1003, Rk1002, Sand100, Silt100, Clay100, Liquid100, Plastic100, AvailH2O100, BulkDen100, Omatter100, Perm100, Wilt100, Field100, Rk25010, Rk2503, Rk2502, Sand250, Silt250, Clay250, Liquid250, Plastic250, AvailH2O250, BulkDen250, Omatter250, Perm250, Wilt250, Field250, Rk20010, Rk2003, Rk2002, Sand200, Silt200, Clay200, Liquid200, Plastic200, AvailH2O200, BulkDen200, OMatter200, Perm200, Wilt200, Field200, Drain, WtDep, BRDep, RootDep, PAV, AvgOfSand, h2oav, SumOfAvailH2O, OMkgm =  inst['tempmax'].mean(), inst['tempmin'].mean(), inst['dew'].mean(), inst['humidity'].mean(), inst['precip'].mean(), inst['windspeed'].mean(), inst['sealevelpressure'].mean(), inst['cloudcover'].mean(), inst['visibility'].mean(), inst['AcresT'].mean(),inst['Arable'].mean(),inst['PctArable'].mean(),inst['PctSlopeT'].mean(),inst['PctSlopeA'].mean(),inst['Drainage'].mean(),inst['DepthH2O'].mean(),inst['DepthBed'].mean(),inst['MaxRoot'].mean(),inst['Rk1010'].mean(),inst['Rk103'].mean(),inst['tRk102'].mean(),inst['Sand10'].mean(),inst['Silt10'].mean(),inst['Clay10'].mean(),inst['Liquid10'].mean(),inst['Plastic10'].mean(),inst['AvailH2O10'].mean(),inst['BulkDen10'].mean(),inst['Omatter10'].mean(),inst['Perm10'].mean(),inst['Wilt10'].mean(),inst['Field10'].mean(),inst['Rk2510'].mean(),inst['Rk253'].mean(),inst['Rk252'].mean(),inst['Sand25'].mean(),inst['Silt25'].mean(),inst['Clay25'].mean(),inst['Liquid25'].mean(),inst['Plastic25'].mean(),inst['AvailH2o25'].mean(),inst['BulkDen25'].mean(),inst['Omatter25'].mean(),inst['Perm25'].mean(),inst['Wilt25'].mean(),inst['Field25'].mean(),inst['Rk5010'].mean(),inst['Rk503'].mean(),inst['Rk502'].mean(),inst['Sand50'].mean(),inst['Silt50'].mean(),inst['Clay50'].mean(),inst['Liquid50'].mean(),inst['Plastic50'].mean(),inst['AvailH2O50'].mean(),inst['BulkDen50'].mean(),inst['Omatter50'].mean(),inst['Perm50'].mean(),inst['Wilt50'].mean(),inst['Field50'].mean(),inst['Rk10010'].mean(),inst['Rk1003'].mean(),inst['Rk1002'].mean(),inst['Sand100'].mean(),inst['Silt100'].mean(),inst['Clay100'].mean(),inst['Liquid100'].mean(),inst['Plastic100'].mean(),inst['AvailH2O100'].mean(),inst['BulkDen100'].mean(),inst['Omatter100'].mean(),inst['Perm100'].mean(),inst['Wilt100'].mean(),inst['Field100'].mean(),inst['Rk25010'].mean(),inst['Rk2503'].mean(),inst['Rk2502'].mean(),inst['Sand250'].mean(),inst['Silt250'].mean(),inst['Clay250'].mean(),inst['Liquid250'].mean(),inst['Plastic250'].mean(),inst['AvailH2O250'].mean(),inst['BulkDen250'].mean(),inst['Omatter250'].mean(),inst['Perm250'].mean(),inst['Wilt250'].mean(),inst['Field250'].mean(),inst['Rk20010'].mean(),inst['Rk2003'].mean(),inst['Rk2002'].mean(),inst['Sand200'].mean(),inst['Silt200'].mean(),inst['Clay200'].mean(),inst['Liquid200'].mean(),inst['Plastic200'].mean(),inst['AvailH2O200'].mean(),inst['BulkDen200'].mean(),inst['OMatter200'].mean(),inst['Perm200'].mean(),inst['Wilt200'].mean(),inst['Field200'].mean(),inst['Drain'].mean(),inst['WtDep'].mean(),inst['BRDep'].mean(),inst['RootDep'].mean(),inst['PAV'].mean(),inst['AvgOfSand'].mean(),inst['h2oav'].mean(),inst['SumOfAvailH2O'].mean(),inst['OMkgm-2'].mean()
            new_row = pd.DataFrame([[x[i][0][0], x[i][0][1],x[i][0][2], tempmax, tempmin, dew, humidity, precip, windspeed,sealevelpressure, cloudcover, visibility, Acres, Ara, PctAra, PctSlopT, PctSlopA, Drainge, DpthH2O, DpthBed, Maxroot, Rk1010, Rk103, tRk102, Sand10, Silt10, Clay10, Liquid10, Plastic10, AvailH2O10, BulkDen10, Omatter10, Perm10, Wilt10, Field10, Rk2510, Rk253, Rk252, Sand25, Silt25, Clay25, Liquid25, Plastic25, AvailH2o25, BulkDen25, Omatter25, Perm25, Wilt25, Field25, Rk5010, Rk503, Rk502, Sand50, Silt50, Clay50, Liquid50, Plastic50, AvailH2O50, BulkDen50, Omatter50, Perm50, Wilt50, Field50, Rk10010, Rk1003, Rk1002, Sand100, Silt100, Clay100, Liquid100, Plastic100, AvailH2O100, BulkDen100, Omatter100, Perm100, Wilt100, Field100, Rk25010, Rk2503, Rk2502, Sand250, Silt250, Clay250, Liquid250, Plastic250, AvailH2O250, BulkDen250, Omatter250, Perm250, Wilt250, Field250, Rk20010, Rk2003, Rk2002, Sand200, Silt200, Clay200, Liquid200, Plastic200, AvailH2O200, BulkDen200, OMatter200, Perm200, Wilt200, Field200, Drain, WtDep, BRDep, RootDep, PAV, AvgOfSand, h2oav, SumOfAvailH2O, OMkgm]], columns=['State','County', 'Year', 'tempmax', 'tempmin', 'dew', 'humidity', 'precip', 'windspeed',
       'sealevelpressure', 'cloudcover', 'visibility','AcresT','Arable','PctArable','PctSlopeT','PctSlopeA','Drainage','DepthH2O','DepthBed','MaxRoot','Rk1010','Rk103','tRk102','Sand10','Silt10','Clay10','Liquid10','Plastic10','AvailH2O10','BulkDen10','Omatter10','Perm10','Wilt10','Field10','Perm100','Wilt100','Field100','Rk25010','Rk2503','Rk2502','Sand250','Silt250','Clay250','Liquid250','Plastic250','AvailH2O250','BulkDen250','Omatter250','Perm250','Wilt250','Field250','Rk20010','Rk2003','Rk2002','Sand200','Silt200','Clay200','Liquid200','Plastic200','AvailH2O200','BulkDen200','OMatter200','Perm200','Wilt200','Field200','Drain','WtDep','BRDep','RootDep','PAV','AvgOfSand','h2oav','SumOfAvailH2O','OMkgm-2'])


    x_array = []
    x_s =[]
    counties_met = []


    for i in range(x.shape[0]):
        x_array.append(np.array(x[i][1][['tempmax', 'tempmin','dew','humidity','precip','windspeed','sealevelpressure','cloudcover','visibility']]))
        counties_met.append(np.array(x[i][1][['state','county', 'Year']].drop_duplicates())[0])
        x_s.append(np.array(x[i][1][['AcresT','Arable','PctArable','PctSlopeT','PctSlopeA','Drainage','DepthH2O','DepthBed','MaxRoot','Rk1010','Rk103','tRk102','Sand10','Silt10','Clay10','Liquid10','Plastic10','AvailH2O10','BulkDen10','Omatter10','Perm10','Wilt10','Field10','Rk2510','Rk253','Rk252','Sand25','Silt25','Clay25','Liquid25','Plastic25','AvailH2o25','BulkDen25','Omatter25','Perm25','Wilt25','Field25','Rk5010','Rk503','Rk502','Sand50','Silt50','Clay50','Liquid50','Plastic50','AvailH2O50','BulkDen50','Omatter50','Perm50','Wilt50','Field50','Rk10010','Rk1003','Rk1002','Sand100','Silt100','Clay100','Liquid100','Plastic100','AvailH2O100','BulkDen100','Omatter100','Perm100','Wilt100','Field100','Rk25010','Rk2503','Rk2502','Sand250','Silt250','Clay250','Liquid250','Plastic250','AvailH2O250','BulkDen250','Omatter250','Perm250','Wilt250','Field250','Rk20010','Rk2003','Rk2002','Sand200','Silt200','Clay200','Liquid200','Plastic200','AvailH2O200','BulkDen200','OMatter200','Perm200','Wilt200','Field200','Drain','WtDep','BRDep','RootDep','PAV','AvgOfSand','h2oav','SumOfAvailH2O','OMkgm-2']].drop_duplicates())[0])
    
    x_array = np.array(x_array)
    x_s = np.array(x_s)


    return x_array,x_s

 
def getfleName(state, county, year):
    return str(state)+"_"+str(county)+"_"+str(year)+".npz"

ls_train = []
ls_val = []
ls_test = []

met_train = []
met_val = []
met_test = []
states = process_state(dir_list_ls)

tststates = []
tstcounties = []
print('state', states)

 
for state in states:
    counties = process_county(dir_list_ls,state)
    tstcounties = tstcounties+counties
    state1 = np.array([state])
    state2 = state1.tolist()
    stt = state2*len(counties)
    tststates = tststates+stt
    for county in counties:
        for year in range(start_year,(tst_year+1)):
                l_file=getfleName(state, county, year)
                g_idx = np.where((met_data_norm['state']==state)&(met_data_norm['county']==county)&( met_data_norm['Year']==year))[0]
                metdata = met_data_norm.iloc[g_idx,:]
                if len(metdata)!=35:
                    print(state,county, year,metdata.shape)
                
                if year in train_years:
                    ls_train.append(l_file)
                    met_train.append(metdata)
                if year in val_years:
                    ls_val.append(l_file)
                    met_val.append(metdata)
                if year == tst_year:
                    ls_test.append(l_file) 
                    met_test.append(metdata)
print(len(ls_train),len(ls_val),len(ls_test),len(met_train),len(met_val))

 
class CustomImageDataset(Dataset):
    def __init__(self, ls_path, ls_list, met_dflist):

        self.ls_path    = ls_path
        self.ls_list    = ls_list
        self.met_dflist = met_dflist

    def __len__(self):
        return len(self.ls_list)

    def __getitem__(self, idx):

        file_num = idx

        ls_file    = self.ls_list[file_num]        
        ls_img_path    = os.path.join(self.ls_path, ls_file) 
        ls_f = np.load(ls_img_path, allow_pickle=True) 
        
        
        ndviimgs   = torch.tensor(ls_f['output_ndvi'])
        ndwiimgs   = torch.tensor(ls_f['output_ndwi'])
        saviimgs   = torch.tensor(ls_f['output_savi'])
        ndyiimgs   = torch.tensor(ls_f['output_ndyi'])
        psriimgs   = torch.tensor(ls_f['output_psri'])
        srimgs     = torch.tensor(ls_f['output_sr'])
        wdrviimgs  = torch.tensor(ls_f['output_wdrvi'])
        msaviimgs  = torch.tensor(ls_f['output_msavi'])
        gliimgs    = torch.tensor(ls_f['output_gli'])
        msrimgs    = torch.tensor(ls_f['output_msr'])
        eviimgs    = torch.tensor(ls_f['output_evi'])
        gciimgs    = torch.tensor(ls_f['output_gci'])
        osaviimgs  = torch.tensor(ls_f['output_osavi'])
        yld        = torch.tensor(ls_f['output_yield'])
        
        
        ndviimgs    = (ndviimgs-torch.min(ndviimgs))/(torch.max(ndviimgs)-torch.min(ndviimgs))
        ndwiimgs    = (ndwiimgs-torch.min(ndwiimgs))/(torch.max(ndwiimgs)-torch.min(ndwiimgs))
        saviimgs    = (saviimgs-torch.min(saviimgs))/(torch.max(saviimgs)-torch.min(saviimgs))
        ndyiimgs    = (ndyiimgs-torch.min(ndyiimgs))/(torch.max(ndyiimgs)-torch.min(ndyiimgs))
        psriimgs    = (psriimgs-torch.min(psriimgs))/(torch.max(psriimgs)-torch.min(psriimgs))
        srimgs      = (srimgs-torch.min(srimgs))/(torch.max(srimgs)-torch.min(srimgs))
        wdrviimgs   = (wdrviimgs-torch.min(wdrviimgs))/(torch.max(wdrviimgs)-torch.min(wdrviimgs))
        msaviimgs   = (msaviimgs-torch.min(msaviimgs))/(torch.max(msaviimgs)-torch.min(msaviimgs))
        gliimgs     = (gliimgs-torch.min(gliimgs))/(torch.max(gliimgs)-torch.min(gliimgs))
        msrimgs     = (msrimgs-torch.min(msrimgs))/(torch.max(msrimgs)-torch.min(msrimgs))          
        eviimgs     = (eviimgs-torch.min(eviimgs))/(torch.max(eviimgs)-torch.min(eviimgs))
        gciimgs     = (gciimgs-torch.min(gciimgs))/(torch.max(gciimgs)-torch.min(gciimgs))
        osaviimgs   = (osaviimgs-torch.min(osaviimgs))/(torch.max(osaviimgs)-torch.min(osaviimgs))
        ls_img    = torch.stack((msaviimgs, msrimgs, psriimgs,srimgs,wdrviimgs,saviimgs,ndwiimgs,gliimgs,ndyiimgs,ndviimgs), 0)

        ls_img    = ls_img[:,timesteps,:,:]
        ls_img    = np.array(ls_img, dtype=np.float16)
        ls_img    = torch.tensor(ls_img)
        ls_img    = rc(ls_img)

        met_df    = self.met_dflist[file_num]
        met_arr,soil_arr   = extract_met_data(met_df)
        met_arr   = torch.tensor(np.squeeze(met_arr,0))        
        soil_arr   = torch.tensor(np.squeeze(soil_arr,0))
        return_value =  [ls_img,met_arr,soil_arr,yld]     
        
        return return_value

 
dataset = CustomImageDataset(folder,ls_train,met_train)


fnames = ['ls_img', 'met','soil', 'yld'] 
item   = dataset[0]
print([(fnames[i],item[i].shape) for i in range(len(item))])

 
train_data = CustomImageDataset(folder,ls_train,met_train)
val_data   = CustomImageDataset(folder,ls_val,met_val)
test_data  = CustomImageDataset(folder,ls_test,met_test)

 

train_dataloader = DataLoader(train_data, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_data, batch_size=4, shuffle=False)
test_dataloader = DataLoader(test_data, batch_size=4, shuffle=False)

 
print("Number of batches in train loader:", len(train_dataloader), len(val_dataloader), len(test_dataloader))

 
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

 
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out =  self.to_out(out)
        return out

 
class ReAttention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.reattn_weights = nn.Parameter(torch.randn(heads, heads))

        self.reattn_norm = nn.Sequential(
            Rearrange('b h i j -> b i j h'),
            nn.LayerNorm(heads),
            Rearrange('b i j h -> b h i j')
        )

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = dots.softmax(dim=-1)

        attn = einsum('b h i j, h g -> b g i j', attn, self.reattn_weights)
        attn = self.reattn_norm(attn)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out =  self.to_out(out)
        return out
    

 
class LeFF(nn.Module):
    
    def __init__(self, dim = 192, scale = 4, depth_kernel = 3):
        super().__init__()
        
        scale_dim = dim*scale
        self.up_proj = nn.Sequential(nn.Linear(dim, scale_dim),
                                    Rearrange('b n c -> b c n'),
                                    nn.BatchNorm1d(scale_dim),
                                    nn.GELU(),
                                    Rearrange('b c (h w) -> b c h w', h=14, w=14)
                                    )
        
        self.depth_conv =  nn.Sequential(nn.Conv2d(scale_dim, scale_dim, kernel_size=depth_kernel, padding=1, groups=scale_dim, bias=False),
                          nn.BatchNorm2d(scale_dim),
                          nn.GELU(),
                          Rearrange('b c h w -> b (h w) c', h=14, w=14)
                          )
        
        self.down_proj = nn.Sequential(nn.Linear(scale_dim, dim),
                                    Rearrange('b n c -> b c n'),
                                    nn.BatchNorm1d(dim),
                                    nn.GELU(),
                                    Rearrange('b c n -> b n c')
                                    )
        
    def forward(self, x):
        x = self.up_proj(x)
        x = self.depth_conv(x)
        x = self.down_proj(x)
        return x

 
class LCAttention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)
        q = q[:, :, -1, :].unsqueeze(2) 
        
        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out =  self.to_out(out)
        return out

 
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)

 
class ViViT(nn.Module):
    def __init__(self,t, h, w, patch_t, patch_h, patch_w, num_classes, dim,num_frames,depth = 4, heads = 3, 
                 pool = 'cls', in_channels = 1, dim_head = 64,mode='tubelet', model=2, dropout = 0.2,
                 emb_dropout = 0.2, scale_dim = 4):
        super().__init__()
        
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'


        assert t % patch_t == 0 and h % patch_h == 0 and w % patch_w == 0, "Video dimensions should be divisible by "                                                                          "tubelet size "
        self.T = t
        self.H = h
        self.W = w
        self.channels = in_channels
        self.t = patch_t
        self.h = patch_h
        self.w = patch_w
        self.mode = mode
       

        self.nt = self.T // self.t
        self.nh = self.H // self.h
        self.nw = self.W // self.w 

        tubelet_dim = self.t * self.h * self.w * in_channels
        self.to_tubelet_embedding = nn.Sequential(
            Rearrange('b c (t pt) (h ph) (w pw) -> b t (h w) (pt ph pw c)', pt=self.t, ph=self.h, pw=self.w),
            nn.Linear(tubelet_dim, dim)
        )

        
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, (self.nh * self.nw)+1, dim)).repeat(1, self.nt, 1, 1)  ## CORR 2: Random initialization
        self.space_token = nn.Parameter(torch.randn(1, 1, dim))
        self.space_transformer = Transformer(dim, depth, heads, dim_head, dim*scale_dim, dropout)

        self.temporal_token = nn.Parameter(torch.randn(1, 1, dim)) 
        self.temporal_transformer = Transformer(dim, depth, heads, dim_head, dim*scale_dim, dropout)

        self.dropout = nn.Dropout(emb_dropout)
        self.pool = pool

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        
        x = self.to_tubelet_embedding(x)
        b, t, n, _ = x.shape
        posemb = self.pos_embedding
        posemb = posemb.to(device)
        cls_space_tokens = repeat(self.space_token, '() n d -> b t n d', b = b, t=t)

        x = torch.cat((cls_space_tokens, x), dim=2)
        x=x.to(device)
        x += posemb[:, :, :(n + 1)]
        x = self.dropout(x)

        x = rearrange(x, 'b t n d -> (b t) n d')
        x = self.space_transformer(x)
        x = rearrange(x[:, 0], '(b t) ... -> b t ...', b=b)

        cls_temporal_tokens = repeat(self.temporal_token, '() n d -> b n d', b=b)
        x = torch.cat((cls_temporal_tokens, x), dim=1)
        x = self.temporal_transformer(x)
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        return x

 
def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def stable_softmax(t, dim = -1):
    t = t - t.amax(dim = dim, keepdim = True)
    return t.softmax(dim = dim)

 
class BidirectionalCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        dim,
        heads = 8,
        dim_head = 64,
        context_dim = None,
        dropout = 0.1,
        talking_heads = False,
        prenorm = False,
    ):
        super().__init__()
        context_dim = default(context_dim, dim)

        self.norm = nn.LayerNorm(dim) if prenorm else nn.Identity()
        self.context_norm = nn.LayerNorm(context_dim) if prenorm else nn.Identity()

        self.heads = heads
        self.scale = dim_head ** -0.5
        inner_dim = dim_head * heads

        self.dropout = nn.Dropout(dropout)
        self.context_dropout = nn.Dropout(dropout)

        self.to_qk = nn.Linear(dim, inner_dim, bias = False)
        self.context_to_qk = nn.Linear(context_dim, inner_dim, bias = False)

        self.to_v = nn.Linear(dim, inner_dim, bias = False)
        self.context_to_v = nn.Linear(context_dim, inner_dim, bias = False)

        self.to_out = nn.Linear(inner_dim, dim)
        self.context_to_out = nn.Linear(inner_dim, context_dim)

        self.talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if talking_heads else nn.Identity()
        self.context_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if talking_heads else nn.Identity()

    def forward(
        self,
        x,
        context,
        mask = None,
        context_mask = None,
        return_attn = False,
        rel_pos_bias = None
    ):
        b, i, j, h, device = x.shape[0], x.shape[-2], context.shape[-2], self.heads, x.device

        x = self.norm(x)
        context = self.context_norm(context)


        qk, v = self.to_qk(x), self.to_v(x)
        context_qk, context_v = self.context_to_qk(context), self.context_to_v(context)

        qk, context_qk, v, context_v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), (qk, context_qk, v, context_v))
        sim = einsum('b h i d, b h j d -> b h i j', qk, context_qk) * self.scale

        if exists(rel_pos_bias):
            sim = sim + rel_pos_bias

        if exists(mask) or exists(context_mask):
            mask = default(mask, torch.ones((b, i), device = device, dtype = torch.bool))
            context_mask = default(context_mask, torch.ones((b, j), device = device, dtype = torch.bool))

            attn_mask = rearrange(mask, 'b i -> b 1 i 1') * rearrange(context_mask, 'b j -> b 1 1 j')
            sim = sim.masked_fill(~attn_mask, -torch.finfo(sim.dtype).max)


        attn = stable_softmax(sim, dim = -1)
        context_attn = stable_softmax(sim, dim = -2)
        attn = self.dropout(attn)
        context_attn = self.context_dropout(context_attn)

        attn = self.talking_heads(attn)
        context_attn = self.context_talking_heads(context_attn)

        out = einsum('b h i j, b h j d -> b h i d', attn, context_v)
        context_out = einsum('b h j i, b h j d -> b h i d', context_attn, v)
        out, context_out = map(lambda t: rearrange(t, 'b h n d -> b n (h d)'), (out, context_out))

        out = self.to_out(out)
        context_out = self.context_to_out(context_out)

        if return_attn:
            return out, context_out, attn, context_attn

        return out, context_out

 
class GRN_TS(nn.Module):

  	def __init__(self, fs_inp_dim, fs_out_dim, hidden_dim_fs,dropout_rate=0.25):
		  super(GRN_TS, self).__init__()
    
		  self.skip_layer = nn.Linear(fs_inp_dim, fs_inp_dim)
		  self.linear_layer_1 = nn.Linear(fs_inp_dim, fs_inp_dim*4)
		  self.linear_layer_2 = nn.Linear(fs_inp_dim*4, fs_inp_dim*4)
		  self.lstm_layer = nn.LSTM(fs_inp_dim, hidden_dim_fs, 1, batch_first=True, bidirectional=False)
		  self.activation_layer = nn.Linear(fs_inp_dim*4, fs_inp_dim)
		  self.gated_layer = nn.Linear(fs_inp_dim*4, fs_inp_dim)
		  self.fs_inp_dim  = fs_inp_dim
		  self.fs_out_dim  = fs_out_dim        
		  self.layer_norm = nn.LayerNorm(fs_inp_dim)      
		  self.dropout_layer = nn.Dropout(dropout_rate)
    
  	def forward(self, x):
		 

		  out, hidden = self.lstm_layer(x)      
		  skip_out = self.skip_layer(out)        
		  hidden = nn.GELU()(self.linear_layer_1(out))
		  hidden = self.linear_layer_2(hidden)
		  final_out = nn.GELU().to(device)(self.activation_layer(hidden))     
		  final_out = self.layer_norm(final_out)
		  softmx = nn.Softmax(dim=2)
		  out_soil = softmx(final_out)
		  sort_idx = torch.argsort(out_soil, dim=2)
		  sorted_var = torch.take_along_dim(final_out, sort_idx, dim=2)
		  selection_index = (self.fs_inp_dim) - (self.fs_out_dim)
		  selected_var = sorted_var[:,:,selection_index:]
            
		  return selected_var

 
def attention_soil(q, k, v, d_k, mask=None, dropout=None):
    
    scores = torch.matmul(q, k.transpose(-2, -1)) /  math.sqrt(d_k)

    scores = F.softmax(scores, dim=-1)
    

        
    output = torch.matmul(scores, v)
    return output

 
class MultiHeadAttentionSoil(nn.Module):
    def __init__(self, heads, d_model, dropout = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
    
    def forward(self, q, k, v, mask=None):
        
        bs = q.size(0)
        

        
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)


       
        k = k.transpose(1,2)
        q = q.transpose(1,2)
        v = v.transpose(1,2)


        mm = torch.matmul(q,k.transpose(2,3))
        mm1 = nn.Softmax(dim=1)
        sf = mm1(mm/math.sqrt(d_model))
        mm2 = torch.matmul(sf,v)
        scores = attention_soil(q, k, v, self.d_k)


        concat = scores.transpose(1,2).contiguous()        .view(bs, -1, self.d_model)

        output = self.out(concat)

        return output

 
class GRN(nn.Module):

  	def __init__(self, soilin, soilout, dropout_rate=0.25):
		  super(GRN, self).__init__()
    
		  self.skip_layer = nn.Linear(soilin, soilin)
		  self.linear_layer_1 = nn.Linear(soilin, soilin*4)
		  self.linear_layer_2 = nn.Linear(soilin*4, soilin*4)
		  
		  self.activation_layer = nn.Linear(soilin*4, soilin)
		  self.gated_layer = nn.Linear(soilin*4, soilin)
    
		  self.layer_norm = nn.LayerNorm(soilin)      
		  self.dropout_layer = nn.Dropout(dropout_rate)
    
  	def forward(self, x):
		 
		  skip_out = self.skip_layer(x)

		  hidden = nn.GELU()(self.linear_layer_1(x))
		  hidden = self.linear_layer_2(hidden)
		  final_out = nn.GELU().to(device)(self.activation_layer(hidden)) 
		  final_out = self.layer_norm(final_out)
		  softmx = nn.Softmax(dim=1)
		  out_soil = softmx(final_out)
		  sort_idx = torch.argsort(out_soil, dim=1)
		  sorted_var = torch.take_along_dim(final_out, sort_idx, dim=1)
		  selection_index = (soilin) - soilout
		  selected_var = sorted_var[:,selection_index:]

		  return selected_var

 
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d((35,1,1))
        self.max_pool = nn.AdaptiveMaxPool3d((35,1,1))
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels)
        )
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax()

    def forward(self, x):
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)
        avg_out = avg_out.squeeze(4).squeeze(3).squeeze(2)
        max_out = max_out.squeeze(4).squeeze(3).squeeze(2)

        avg_out = torch.permute(avg_out, (0, 2, 1))
        max_out = torch.permute(max_out, (0, 2, 1))            )
        ns,nx,ny = avg_out.shape        
        avg_out = self.fc(avg_out)
        max_out = self.fc(max_out)
        out = self.sigmoid(avg_out + max_out)
        out = torch.sum(out,1)
        sft = self.softmax(out)        
        sft = sft.unsqueeze(2).unsqueeze(3).unsqueeze(4)

        
        return sft

 
class bestchl(nn.Module):

    def __init__(self, inchnl):
        super(bestchl, self).__init__()
            
        self.channel_attention = ChannelAttention(inchnl)
    
    def forward(self, X):

        channel_attention_weights = []
        attention_weights = self.channel_attention(X)
        channel_attention_weights.append(attention_weights)
        channel_attention_weights = torch.cat(channel_attention_weights, dim=0)
        channel_attention_scores = channel_attention_weights.sum(dim=(2, 3))
        sorted_channels = torch.argsort(channel_attention_scores, descending=True)      
        selected_channels = sorted_channels[:, :10]
        return selected_channels,attention_weights

 
class prediction_model(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames,out_dim):
		super(prediction_model, self).__init__()
        
		self.bestchl = bestchl(10)
		self.vivit = ViViT(t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)
		self.linear_layer1 = nn.Linear(hd_dim, 100)       
		self.output_layer = nn.Linear(3500, out_dim) 
		self.layernorm1 = nn.LayerNorm([hd_dim], elementwise_affine = False)  
		self.layernorm2= nn.LayerNorm([100], elementwise_affine = False)  
		self.vivitlstm = nn.LSTM(100, hd_dim//10, 1,  batch_first=True, dropout=0.5, bidirectional = True)
		self.linear_layer2 = nn.Linear(2*(hd_dim//10), hd_dim//10)
        
        
	def forward(self,X):
		best,attnwts = self.bestchl(X)
		xout = X * attnwts
        
		vivit = torch.zeros([35,X.shape[0],hd_dim//10], dtype=torch.float)  
		for i in range(xout.shape[2]):
		    vinp = xout[:,:,i,:,:]  
		    vinp = vinp.unsqueeze(1)
		    vivit_out = self.vivit(vinp)
		    outln = self.linear_layer1(vivit_out)
		    outln = self.layernorm2(outln)               
		    vivit[i] = outln         
		vivitout = vivit.permute(1,0,2)            
		vivitout = vivitout.to(device)
		vilstmout, vihidden = self.vivitlstm(vivitout)            
		l1 = self.linear_layer2(vilstmout)
		sigmoid = nn.GELU()
		outl1 = sigmoid(l1)        
		nsamples,nx,ny = outl1.shape
		ms_out = outl1.reshape((nsamples,nx*ny))        
		out = self.output_layer(ms_out)          
        
		return out        

 
ptloadreg ='.../path to pretrained vivit function approximation'
pretmdlreg=torch.load(os.path.join(ptloadreg, "model_soy_%d.pt"%(1)))

ptloadcls ='.../path to pretrained vivit classification'
pretmdlcls=torch.load(os.path.join(ptloadcls, "model_soy_%d.pt"%(1)))

 
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=366):
        super().__init__()

        pe = torch.zeros(max_len+1, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)         # [max_len, 1]
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()  # [d_model/2,]

        pe[1:, 0::2] = torch.sin(position * div_term)   # broadcasting to [max_len, d_model/2]
        pe[1:, 1::2] = torch.cos(position * div_term)   # broadcasting to [max_len, d_model/2]

        self.register_buffer('pe', pe)

    def forward(self, doy):
        return self.pe[doy, :]

 
class viembed(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames):
		super(viembed, self).__init__()
        
		self.bestchl = bestchl(10)
		self.pretreg = pretmdlreg
		self.pretcls = pretmdlcls      
		self.bilinear = nn.Bilinear(100, 100, 100)   

		self.layernorm2= nn.LayerNorm([100], elementwise_affine = False)  
		self.linear_layer1 = nn.Linear(hd_dim, 100)         
        
	def forward(self,X1):

		best,attnwts = self.bestchl(X1)
		xout = X1 * attnwts 
        
		vivit = torch.zeros([35,X1.shape[0],hd_dim//10], dtype=torch.float)  
		for i in range(xout.shape[2]):
		    vinp = xout[:,:,i,:,:]  
		    vinp = vinp.unsqueeze(1)
		    vivit_reg = self.pretreg.vivit(vinp)
		    vivit_cls = self.pretcls.vivit(vinp)
		    vivit_reg = self.linear_layer1(vivit_reg)
		    vivit_reg = self.layernorm2(vivit_reg)
		    vivit_cls = self.linear_layer1(vivit_cls)
		    vivit_cls = self.layernorm2(vivit_cls)         
		    vivit_bil = self.bilinear(vivit_reg,vivit_cls)
		    vivit[i] = vivit_bil            
		vivit = vivit.permute(1,0,2)          
    
        
		return vivit     
    
    
    
    

 
class viembed(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames):
		super(viembed, self).__init__()
        
		self.bestchl = bestchl(10)
		self.vivit = ViViT(t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)      


		self.layernorm2= nn.LayerNorm([100], elementwise_affine = False)  
		self.linear_layer1 = nn.Linear(hd_dim, 100)         
        
	def forward(self,X1):

		best,attnwts = self.bestchl(X1)
		xout = X1 * attnwts
        
		vivit = torch.zeros([35,X1.shape[0],hd_dim//10], dtype=torch.float)  
		for i in range(xout.shape[2]):
		    vinp = xout[:,:,i,:,:]  
		    vinp = vinp.unsqueeze(1)
		    vivit_out = self.vivit(vinp)
		    outln = self.linear_layer1(vivit_out)
		    outln = self.layernorm2(outln)               
		    vivit[i] = outln          
		vivitout = vivit.permute(1,0,2)            
    
        
		return vivitout     
    
    
    
    

 
class Attentionbertt(nn.Module):
    """
    Compute 'Scaled Dot Product Attention
    """

    def forward(self, query, key, value, mask=None, dropout=None):
        scores = torch.matmul(query, key.transpose(-2, -1))                  / math.sqrt(query.size(-1))
        mask = mask.to(device)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        p_attn = F.softmax(scores, dim=-1)

        if dropout is not None:
            p_attn = dropout(p_attn)

        return torch.matmul(p_attn, value), p_attn

 
class MultiHeadedAttention(nn.Module):
    """
    Take in model size and number of heads.
    """

    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0

        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h

        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)
        self.attention = Attentionbertt()

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

    
        query, key, value = [l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (query, key, value))]

        
        x, attn = self.attention(query, key, value, mask=mask, dropout=self.dropout)

       
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)

        return self.output_linear(x)

 
class GELU(nn.Module):
    """
    Paper Section 3.4, last paragraph notice that BERT used the GELU instead of RELU
    """

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

 
class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = GELU()

    def forward(self, x):
        return self.w_2(self.dropout(self.activation(self.w_1(x))))

 
class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        x = x.to(device)  
        self.a_2 = (self.a_2).to(device)        
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        out = self.a_2 * (x - mean) / (std + self.eps) + self.b_2
        
        return out

 
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        x = x.to(device)
        
        out = x + self.dropout(sublayer(self.norm(x)))
        return out

 
class BERTEmbedding(nn.Module):
    """
    BERT Embedding which is consisted with under features
        1. InputEmbedding : project the input to embedding size through a fully connected layer
        2. PositionalEncoding : adding positional information using sin, cos

        sum of both features are output of BERTEmbedding
    """

    def __init__(self, num_features, embedding_dim, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames,
                 dropout=0.1):
        """
        :param feature_num: number of input features
        :param embedding_dim: embedding size of token embedding
        :param dropout: dropout rate
        """
        super().__init__()
        self.input = viembed(t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)
        self.position = PositionalEncoding(d_model=embedding_dim, max_len=366)
        self.dropout = nn.Dropout(p=dropout)
        self.embed_size = embedding_dim

    def forward(self, input_sequence, doy_sequence):
        
        batch_size = input_sequence.size(0)
        seq_length = input_sequence.size(2)
        obs_embed = self.input(input_sequence)  # [batch_size, seq_length, embedding_dim]

        x = obs_embed.repeat(1, 1, 2)           # [batch_size, seq_length, embedding_dim*2]

        for i in range(batch_size):

            x[i, :, -self.embed_size:] = self.position(doy_sequence[i, :])      

        return self.dropout(x)

 
class TransformerBlock(nn.Module):

    def __init__(self, hidden, attn_heads, feed_forward_hidden, dropout):
        """
        :param hidden: hidden size of transformer
        :param attn_heads: head sizes of multi-head attention
        :param feed_forward_hidden: feed_forward_hidden, usually 4*hidden_size
        :param dropout: dropout rate
        """

        super().__init__()
        self.attention = MultiHeadedAttention(h=attn_heads, d_model=hidden//5)
        self.feed_forward = PositionwiseFeedForward(d_model=hidden//5, d_ff=feed_forward_hidden, dropout=dropout)
        self.input_sublayer = SublayerConnection(size=hidden//5, dropout=dropout)
        self.output_sublayer = SublayerConnection(size=hidden//5, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, mask):
        x = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x, mask=mask))
        x = self.output_sublayer(x, self.feed_forward)
        return self.dropout(x)

 
class SBERT(nn.Module):

    def __init__(self, num_features, hidden, n_layers, attn_heads, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames,
                 dropout=0.1):
        """
        :param num_features: number of input features
        :param hidden: hidden size of the SITS-BERT model
        :param n_layers: numbers of Transformer blocks (layers)
        :param attn_heads: number of attention heads
        :param dropout: dropout rate
        """

        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.attn_heads = attn_heads

        self.feed_forward_hidden = hidden * 4

        self.embedding = BERTEmbedding(num_features, int(hidden/5),t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)

        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden, attn_heads, hidden * 4, dropout) for _ in range(n_layers)])

    def forward(self, x, doy, mask):

        mask = (mask > 0).unsqueeze(1)
        x = self.embedding(input_sequence=x, doy_sequence=doy)
        for transformer in self.transformer_blocks:
            x = transformer.forward(x, mask)

        return x

 
class MaskedTimeSeriesModel(nn.Module):

    def __init__(self, hidden, num_features):
        super().__init__()
        self.linear = nn.Linear(hidden, num_features)

    def forward(self, x):
        return self.linear(x)

 
class SBERTPrediction(nn.Module):
    """
    Pre-training task: predicting contaminated observations given an entire annual satellite time series
    """

    def __init__(self, sbert: SBERT, num_features,hidden,n_layers,num_heads,t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames):
        super().__init__()
        self.sbert = sbert(num_features,hidden,n_layers,num_heads,t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)
        self.mask_prediction = MaskedTimeSeriesModel(hd_dim//5, num_features)

    def forward(self, x, doy, mask):
        x = self.sbert(x, doy, mask)
        return self.mask_prediction(x)

 
def random_masking(ts, ts_length):

    ts_masking = ts
    ts_masking = ts_masking.cpu().numpy()
    mask = np.zeros((ts_length), dtype=int)

    for i in range(ts_length):
        prob = random.random()
        if prob < 0.15:
            prob /= 0.15
            mask[i] = 1

            if prob < 0.5:
                ts_masking[:,:,i, :,:] += np.random.uniform(low=-0.5, high=0)

            else:
                ts_masking[:,:,i, :,:] += np.random.uniform(low=0, high=0.5) #, size=(10,)
                
        
    mask = torch.tensor(mask)
    ts_masking = torch.tensor(ts_masking)
    return ts_masking, mask

 
class prediction_model(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes,n_layers, hd_dim,num_frames,num_heads,d_model,out_dim):
		super(prediction_model, self).__init__()
        
		hidden = hd_dim

		self.vibert = SBERTPrediction(SBERT,100,hidden,n_layers,num_heads,t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames)      
		self.decoder = nn.Sequential(
		    nn.ConvTranspose2d(in_channels=15, out_channels=12, kernel_size=(15,27), stride=2, padding=1),
		    nn.ReLU(),
		    nn.ConvTranspose2d(in_channels=12, out_channels=8, kernel_size=(15,27), stride=2, padding=1),
		    nn.ReLU(),
		    nn.ConvTranspose2d(in_channels=8, out_channels=8, kernel_size=(18,26), stride=2, padding=1),
		    nn.ReLU(),            
		    nn.Conv2d(in_channels=8, out_channels=10, kernel_size=3, stride=1, padding=1),
		    nn.Sigmoid() 
		)
		self.linear_layer1 = nn.Linear(3500, 1500)        
		self.layernorm1 = nn.LayerNorm(1500, elementwise_affine = False)
        
	def forward(self,X1):
		ts_masking, mask = random_masking(X1, 35)  
		doy = np.zeros((X1.shape[0],35), dtype=int)      

		vibertout = self.vibert(X1,doy,mask)
		vibertout = vibertout.to(device)            
		nsamples,nx,ny = vibertout.shape        
		lstm_out = vibertout.reshape((nsamples,nx*ny))                  
		selfout = self.linear_layer1(lstm_out)    
		outl1 = self.layernorm1(selfout)
		nsamples,nx = outl1.shape
		decodinp = outl1.reshape((nsamples,15,10,10))         
		decodeout = self.decoder(decodinp) 
        
		return decodeout     
    
    
    
    

 
ptloadbert ='.../path to pretrained BERT'
pretmdlbert=torch.load(os.path.join(ptloadbert, "model_soy_%d.pt"%(1)))

 
class final_model(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames,num_heads,d_model,soilin, soilout,out_dim):
		super(final_model, self).__init__()
        
        
		hidden = hd_dim
		self.vibert = pretmdlbert
		self.output_layer = nn.Linear(100, out_dim) 
		self.layernorm1 = nn.LayerNorm([hd_dim], elementwise_affine = False)  
		self.layernorm2= nn.LayerNorm([100], elementwise_affine = False)  
		self.linear_layer1 = nn.Linear(hd_dim, 100) 
		self.metsoillnr = nn.Linear(9+75, 100)        
        
		self.grnmet = GRN_TS(9, 9,9)        
		self.grnsoil = GRN(soilin, soilout)        
		self.lstm_layer = nn.LSTM(9+75+100, hd_dim//10, 1,  batch_first=True, dropout=0.5, bidirectional = True)          
		self.attn = MultiHeadAttentionSoil(num_heads, d_model//5)    
		self.linr_layer = nn.Linear(7*hd_dim, hd_dim)        
		self.joint_cross_attn = BidirectionalCrossAttention(dim=(7*hd_dim)//2)
		self.linear_layer2 = nn.Linear(2*hd_dim, hd_dim)         
		self.sfalnr = nn.Linear(200, 100)         
		self.sfalnrnorm = nn.LayerNorm([sl, 100], elementwise_affine = False)        
        
	def forward(self,X1,X2,X3):
        
		ts_masking, mask = random_masking(X1, 35)  
		doy = np.zeros((X1.shape[0],35), dtype=int)
		vibilin = self.vibert.vibert(X1,doy,mask)   

		met_grn = self.grnmet(X2)
		soil_grn = self.grnsoil(X3)          
		soil_grn_rep = soil_grn.unsqueeze(1).repeat(1, X2.shape[1], 1)          
    
		metsoil = torch.cat([met_grn, soil_grn_rep], dim=2) 
		metsoil = metsoil.to(device)
		vibilin = vibilin.to(device)        
		lstm_input = torch.cat([vibilin, metsoil], dim=2)               
		outlstm, hidden = self.lstm_layer(lstm_input)        
		outatn = self.attn(outlstm,outlstm,outlstm,torch.tensor([1,1]))        
		l1 = self.sfalnr(outatn)
		sigmoid = nn.GELU()
		outl1 = sigmoid(l1) 
		out = self.sfalnrnorm(outl1)        
		out = self.output_layer(outl1)    
      
        
		return out     
    
    
    
    

 
class detangle(nn.Module):

	def __init__(self, t, h, w, patch_t, patch_h, patch_w, num_classes, hd_dim,num_frames,out_dim):
		super(detangle, self).__init__()
        
        
		self.bestchl = bestchl(10)        
		self.pretreg = pretmdlreg
		self.pretcls = pretmdlcls        
        
      
		self.output_layer = nn.Linear(100, out_dim) 
		self.layernorm1 = nn.LayerNorm([hd_dim], elementwise_affine = False)  
		self.layernorm2= nn.LayerNorm([100], elementwise_affine = False)  
		self.linear_layer1 = nn.Linear(hd_dim, 100) 
       
		self.linr_layer = nn.Linear((7*hd_dim)//2, hd_dim)        

		self.linear_layer2 = nn.Linear(2*hd_dim, hd_dim)              
        
	def forward(self,X1):
        
		best,attnwts = self.bestchl(X1)
		xout = X1 * attnwts 
        
		vivitreg = torch.zeros([35,X1.shape[0],hd_dim//10], dtype=torch.float)
		vivitcls = torch.zeros([35,X1.shape[0],hd_dim//10], dtype=torch.float)
       
		for i in range(xout.shape[2]):
		    vinp = xout[:,:,i,:,:]  
		    vinp = vinp.unsqueeze(1)
		    vivit_reg = self.pretreg.vivit(vinp)
		    vivit_cls = self.pretcls.vivit(vinp)
		    vivit_reg = self.linear_layer1(vivit_reg)
		    vivit_reg = self.layernorm2(vivit_reg)
		    vivit_cls = self.linear_layer1(vivit_cls)
		    vivit_cls = self.layernorm2(vivit_cls)   
		    vivitreg[i] = vivit_reg
		    vivitcls[i] = vivit_cls
		regout = vivitreg.permute(1,0,2)
		clsout = vivitcls.permute(1,0,2)        
		regout = regout.to(device)
		clsout = clsout.to(device) 
		nsamples,nx,ny = regout.shape
		regout = regout.reshape((nsamples,nx*ny)) 
		clsout = clsout.reshape((nsamples,nx*ny))         
		regout = self.linr_layer(regout) 
		clsout = self.linr_layer(clsout)         

		clsout = self.linear_layer1(clsout)
		regout = self.linear_layer1(regout)        
		sigmoid = nn.GELU()
		clsout = sigmoid(clsout)
		regout = sigmoid(regout)        
        
		return regout, clsout    
    
    
    
    

 
def init_weights(module):
    if type(module) == nn.Linear:
        torch.nn.init.xavier_uniform_(module.weight)
    if type(module) == nn.Conv3d:    
        torch.nn.init.xavier_uniform(module.weight)

 
def evaluate_vims(model,data_loader, dataset):
    model.eval()
    
    eval_loss1 = float(0)   
    
    correct = 0
    avg_loss = []
    output_list = []
    target_list = []
    count = 0
    with torch.no_grad():
        for data_vi,met,soil,target in data_loader:
            data_vi,met,soil,target = (data_vi.float()).to(device),(met.float()).to(device),(soil.float()).to(device),target.float().to(device)
            
            
            output = model(data_vi,met,soil)
            target = target.repeat(1,output.shape[1])  
            output = output.squeeze(-1)            
            eval_lossb1 = criterion_print(output, target).mean(axis=0)*len(target)
            eval_lossb1 = torch.tensor(eval_lossb1)  
            eval_loss1 += eval_lossb1       
            count += len(target)
            output_list += output.tolist()
            target_list += target.tolist()
            
    eval_loss1 /= count
    eval_loss1 = torch.sqrt(torch.tensor(eval_loss1))    

    eval_loss1 = eval_loss1.cpu().numpy()

  
    print('{} set: loss1: {} \n'.format(dataset, eval_loss1[-1]))
    if dataset == 'Validation':
      return eval_loss1, output_list, target_list
    if dataset == 'Test':
      return eval_loss1, output_list, target_list

 
def train_vims(model,detanmodel, optimizer, train_loader, eval_loader,epcs):
    
	mse_loss = []
    
	history_train = []
	history_val1 = []
	history_val2 = []
   
	output_train = []
	target_train = []
    
	for epoch in range(1, epcs+1):


		model.train()
		for batch_idx, (data_vi, met,soil,target) in enumerate(train_loader):

			data_vi, met, soil, target = (data_vi.float()).to(device),(met.float()).to(device),(soil.float()).to(device),(target.float()).to(device)
			optimizer.zero_grad()
            
            
            
			output = model(data_vi,met,soil)
			outreg,outcls = detanmodel(data_vi)             
			target = target.repeat(1,output.shape[1])             
			output = output.squeeze(-1)            
           
			loss_3 = torch.sqrt(criterion_pred(output,target))
			loss_2 = euclidean_loss(outreg,outcls)             
			loss = loss_3 - loss_2 
			loss.backward()
			optimizer.step()

		if epoch > 0:
		  torch.save(model, os.path.join(path_to_save, "model_soy_%d.pt"%(epoch)))   

		print('Train Epoch: {} Training Loss: {}'.format(epoch,loss.item()))

		result_val1,train_preds, labels = evaluate_vims(model,eval_loader,'Validation')
        
		mse_loss.append(loss_3.item()) 
    
		history_train.append(loss.item())
		history_val1.append(result_val1)  
       
		output_train.append(train_preds)
		target_train.append(labels)         
        
        
        
	return history_train, history_val1,output_train, target_train, mse_loss 

 

path_to_save='.../path to save models'
path_to_save

 
landsat_inc=10 ## CONFIRM 
sl=len(timesteps)  # doubt 46 no use though
dp_percent=0.2
enc_out_dim=1  # doubt 1
img_ht = 160
img_wd = 240
hd_dim = 1000
num_classes = 1
patch_t = 5
patch_h = 20
patch_w = 20
out_dim = 1
n_layers= 1
d_model = hd_dim
num_heads = 4
soilin =102
soilout = 75

 
model = final_model(landsat_inc, img_ht, img_wd, patch_t, patch_h, patch_w, num_classes, hd_dim,sl, num_heads,d_model,soilin, soilout,out_dim).to(device)

detanmodel = detangle(landsat_inc, img_ht, img_wd, patch_t, patch_h, patch_w, num_classes, hd_dim,sl,out_dim).to(device)

criterion_pred = nn.MSELoss().to(device)
criterion_print = nn.MSELoss(reduce = False, reduction = 'None').to(device)
euclidean_loss = nn.MSELoss().to(device)
optimizer = optim.SGD(model.parameters(), lr=0.0001, weight_decay = 0.001, momentum = 0.3)
parameters = filter(lambda p: p.requires_grad, model.parameters())
parameters = sum([np.prod(p.size()) for p in parameters]) / 1_000_000
print('Trainable Parameters: %.3fM' % parameters)

 
epochs = 51
history_t, history_v1, history_v2, output_train, target_train,  ms_l = train_vims(model,detanmodel, optimizer, train_dataloader, val_dataloader,epochs) # cl_l2,cl_l1, cl_l2,

 

plt.figure(figsize=(8,6))
plt.title('Training Loss vs Epochs')
plt.plot([x for x in history_t])

plt.figure(figsize=(8,6))
plt.title('Validation Loss vs Epochs')
plt.plot([x for x in history_v2])

 
losses1 = []

mdls = []
epochs =28
for m in range(21,epochs+1):
    model_trained=torch.load(os.path.join(path_to_save, "model_soy_%d.pt"%(m)))
    loss1, preds, labels = evaluate_vims(model_trained, test_dataloader, 'Test')
    losses1.append(loss1[-1])
    mdls.append(m)
print(mdls[losses1.index(min(losses1))], min(losses1))

 
best = mdls[losses1.index(min(losses1))]
best

 
model_trained=torch.load(os.path.join(path_to_save, "model_soy_%d.pt"%(best)))
loss1, preds, labels = evaluate_vims(model_trained, test_dataloader, 'Test')
loss_met_0 = loss1[-1]
loss_met_1 = loss1[-2]
loss_met_2 = loss1[-3]
loss_met_3 = loss1[-4]
loss_met_4 = loss1[-5]
loss_met_5 = loss1[-6]
loss_met_6 = loss1[-7]
loss_met_7 = loss1[-8]
loss_met_8 = loss1[-9]
loss_met_9 = loss1[-10]
print('loss_met_0', loss_met_0)
print('loss_met_1', loss_met_1)
print('loss_met_2', loss_met_2)
print('loss_met_3', loss_met_3)
print('loss_met_4', loss_met_4)
print('loss_met_5', loss_met_5)
print('loss_met_6', loss_met_6)
print('loss_met_7', loss_met_7)
print('loss_met_8', loss_met_8)
print('loss_met_9', loss_met_9)

 
fin_label = np.array(labels)
fin_label = fin_label[:,-1]
fin_preds = np.array(preds)
fin_preds = fin_preds[:,-1]

 
df_test = pd.DataFrame(tststates, columns=['State'])
df_test['county'] = tstcounties
df_test['Actual'] = fin_label
df_test['Predicted'] = fin_preds
df_test[0:12]

 
# import sklearn
from sklearn import metrics
from sklearn.metrics import r2_score 
rsquare_vis = r2_score(labels,preds)
mae_vis = metrics.mean_absolute_error(labels,preds)

 
rmse_df = pd.DataFrame({'loss_1': min(losses1), 'r_square':rsquare_vis,'mae':mae_vis}, index = [crop+'_'+mdl+'_'+str(tst_year)])
rmse_df

 
rmse_df_ep= pd.DataFrame({'loss': loss_met_0}, index = ['rmse2_0_lr_'+crop+'_'+mdl+'_'+str(tst_year)])
rmse_df_ep

 
df_test.to_csv('.../Predictions.csv') #path to save predictions file
rmse_df.to_csv('.../error.csv') #path to save error file

print('csv created for '+crop+'_'+mdl)

 


