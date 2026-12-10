"""
wrangling_tasks.py — Production Data Wrangling with Pandas at Scale
Data Science Club (DSC KLE) — Sprint Challenge Week 3

Instructions for Recruits:
1. Update STUDENT_USN with your KLE USN.
2. Complete the functions marked with # TODO:
   - optimize_memory(df)
   - clean_and_impute(df)
   - build_device_pivot(df)
3. Verify your solution locally:
   python verify_submission.py
   or
   pytest test_wrangling.py -v
"""

from typing import Tuple
import pandas as pd
import numpy as np

# ==============================================================================
# RECRUIT IDENTIFIER
# ==============================================================================
STUDENT_USN = "01FE25BCS343"  # e.g., "01FE25BCS122"


def optimize_memory(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """
    Downcast numerical types and convert low-cardinality strings to 'category'
    to achieve at least 40% memory reduction.
    
    Operations required:
    - Downcast float64 columns ('temperature', 'voltage') to 'float32'
    - Downcast int64 column ('error_code') to 'int16'
    - Convert object string columns ('status', 'operating_mode') to 'category'
    
    Args:
        df (pd.DataFrame): Raw unoptimized DataFrame
        
    Returns:
        Tuple[pd.DataFrame, float]: (optimized_dataframe, percentage_memory_reduction)
    """
    initial_mem = df.memory_usage(deep=True).sum()

    df_opt = df.copy()
    df_opt["temperature"] = df_opt["temperature"].astype("float32")
    df_opt["voltage"] = df_opt["voltage"].astype("float32")
    df_opt["error_code"] = df_opt["error_code"].astype("int16")
    df_opt["status"] = df_opt["status"].astype("category")
    df_opt["operating_mode"] = df_opt["operating_mode"].astype("category")

    final_mem = df_opt.memory_usage(deep=True).sum()
    pct_reduction = float(((initial_mem - final_mem) / initial_mem) * 100.0) if initial_mem > 0 else 0.0
    return df_opt, pct_reduction


def clean_and_impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and impute dirty telemetry records without data leakage:
    1. Parse 'timestamp' into datetime64 objects using pd.to_datetime(..., format='mixed').
    2. Normalize 'status' column to uppercase (e.g. 'online' -> 'ONLINE').
    3. Drop exact duplicate records.
    4. Impute missing 'temperature' by forward-filling (ffill) within each device_id group.
       Any remaining leading NaNs should be filled with the overall temperature median.
    5. Impute missing 'voltage' using the median voltage per device_id.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        
    Returns:
        pd.DataFrame: Cleaned DataFrame with 0 missing values and no duplicates.
    """
    cleaned = df.copy()

    # Parse mixed-format timestamps and normalize status strings before deduplication
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], format="mixed")
    cleaned["status"] = cleaned["status"].astype(str).str.strip().str.upper()

    # Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Sort chronologically within each device for time-series forward-fill, then restore order
    cleaned = cleaned.sort_values(["device_id", "timestamp"])
    cleaned["temperature"] = cleaned.groupby("device_id")["temperature"].ffill()
    cleaned["temperature"] = cleaned["temperature"].fillna(cleaned["temperature"].median())

    # Impute missing voltage with per-device median (fallback to global median if a device has all NaNs)
    device_voltage_median = cleaned.groupby("device_id")["voltage"].transform("median")
    cleaned["voltage"] = cleaned["voltage"].fillna(device_voltage_median)
    cleaned["voltage"] = cleaned["voltage"].fillna(cleaned["voltage"].median())

    return cleaned.sort_index()


def build_device_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a summary pivot table:
    - Index: 'operating_mode'
    - Columns: 'status'
    - Values: 'temperature'
    - Aggregation function: 'mean' (rounded to 2 decimal places)
    - Fill any missing combinations with 0.0
    
    Args:
        df (pd.DataFrame): Cleaned telemetry DataFrame
        
    Returns:
        pd.DataFrame: Pivot table DataFrame
    """
    pivot = pd.pivot_table(
        df,
        index="operating_mode",
        columns="status",
        values="temperature",
        aggfunc="mean",
        fill_value=0.0,
        observed=False,
    )
    return pivot.round(2).fillna(0.0)
