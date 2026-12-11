from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

CropName = Literal["rice", "wheat", "maize", "cotton", "soybean"]


class Static(BaseModel):
    lat: float = Field(ge=-60, le=70)
    lon: float = Field(ge=-180, le=180)
    nitrogen: float = Field(ge=0.05, le=5, description="Total soil nitrogen, g/kg")
    phosphorus: float = Field(ge=0.5, le=150, description="Olsen P, mg/kg")
    potassium: float = Field(ge=20, le=900, description="Exchangeable K, mg/kg")
    ph: float = Field(ge=3.5, le=10)
    organic_carbon: float = Field(ge=0.05, le=8, description="Organic carbon, %")
    clay: float = Field(ge=0, le=90, description="%")
    sand: float = Field(ge=0, le=95, description="%")
    n_applied: float = Field(ge=0, le=600, description="Fertiliser N, kg/ha (season total)")
    irrigation_mm: float = Field(ge=0, le=2000, description="Irrigation, mm (season total)")


class Weather(BaseModel):
    """Weekly series, oldest first. tmax/tmin °C, rain mm/week, solar MJ/m²/day, rh %."""
    tmax: list[float] = Field(min_length=1, max_length=24)
    tmin: list[float] = Field(min_length=1, max_length=24)
    rain: list[float] = Field(min_length=1, max_length=24)
    solar: list[float] = Field(min_length=1, max_length=24)
    rh: list[float] = Field(min_length=1, max_length=24)


class Satellite(BaseModel):
    """Weekly composites; use null for cloudy / missing weeks."""
    ndvi: list[Optional[float]] = []
    evi: list[Optional[float]] = []
    ndwi: list[Optional[float]] = []


class Field_(BaseModel):
    crop: CropName
    static: Static
    weather: Weather
    satellite: Optional[Satellite] = None
    true_yield: Optional[float] = Field(default=None, description="Only present for simulated demo fields")

    @field_validator("weather")
    @classmethod
    def _equal_lengths(cls, w: Weather):
        n = {len(w.tmax), len(w.tmin), len(w.rain), len(w.solar), len(w.rh)}
        if len(n) != 1:
            raise ValueError("weather series must all have the same number of weeks")
        return w


class OptimizeRequest(Field_):
    crop_price: float = Field(default=24000, gt=0, description="Price per tonne")
    n_cost: float = Field(default=14, ge=0, description="Cost per kg of N")
    irr_cost: float = Field(default=45, ge=0, description="Cost per mm of irrigation per ha")


class LiveRequest(BaseModel):
    crop: CropName
    lat: float = Field(ge=-60, le=70)
    lon: float = Field(ge=-180, le=180)
    sowing_date: date


class SoilRequest(BaseModel):
    lat: float = Field(ge=-60, le=70)
    lon: float = Field(ge=-180, le=180)
