SpInN recommends SRIs relevant to various earth observation applications. It can be used for any satellite. Currently tested for MODIS

Additionally we can include meteorological and data (if applicable to application)

%%%%%%%%% Data Download %%%%%%%%%%%%%%%%%%

Download geotiff images from GEE for the satellites.

*This data needs pre-processing for missing values and preparation in the form suitable to be used in ML models i.e. conversion into .npz files to be used as input to ML/DL models

 

%%%%%%%%% Data Preparation %%%%%%%%%%%%%%%%%%

Calculate each SRI by applying formula at each pixel of the image. Stack the new matrix obtained for each SRI one over the other. Convert individual raw tif images into .npz files representing image time series of SRI images for a year for each location.

%%%%%%%%% Model-SpInN %%%%%%%%%%%%%%%%%%

The kernel size of CNN module in encoders need to be changes as per satellite and the timeseries length is different depending on satellite and crop.