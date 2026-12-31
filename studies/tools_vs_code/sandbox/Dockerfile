# One image for every arm. The expert library is NOT in it: it is mounted only in the Library arm.
# The full image, because rasterio needs libexpat, which the slim one lacks.
FROM python:3.12
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.16.3 rasterio==1.4.4 xarray==2025.11.0 rioxarray==0.20.0 pandas==2.3.3
ENV PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp HOME=/tmp
WORKDIR /work
