WITH tab_bronze AS(
    SELECT 
        datetime
        ,open
        ,high
        ,LAG(high, 1, high) OVER (ORDER BY datetime) AS high_previous
        ,low
        ,LAG(low, 1, low) OVER (ORDER BY datetime) AS low_previous
        ,close
        ,tick_volume
        ,spread
        ,real_volume
        ,(high - low) AS candle_size
        ,ABS(close - open) AS candle_body_size
        ,CASE 
            WHEN close > open THEN 1
            ELSE 0
        END AS bullish_candle
        ,CASE 
            WHEN LAG(close, 1, close) OVER (ORDER BY datetime) > LAG(open, 1, open) OVER (ORDER BY datetime) THEN 1
            ELSE 0
        END AS bullish_candle_previous
        ,CASE 
            WHEN close < open THEN 1
            ELSE 0
        END AS bearish_candle
        ,CASE 
            WHEN LAG(close, 1, close) OVER (ORDER BY datetime) < LAG(open, 1, open) OVER (ORDER BY datetime) THEN 1
            ELSE 0
        END AS bearish_candle_previous
        ,CASE 
            WHEN close = open THEN 1
            ELSE 0
        END AS doji_candle
        
    FROM {symbol}_{freq}_bronze

    WHERE DATE(datetime) = '{date}'
)

SELECT
    datetime
    ,open
    ,high
    ,low
    ,close
    ,tick_volume
    ,candle_size
    ,candle_body_size
    ,candle_body_size / candle_size AS candle_body_percentage
    ,bullish_candle
    ,bearish_candle
    ,doji_candle
    ,CASE
        WHEN bullish_candle = 1 THEN 1.0 - (high - close) / candle_size
        WHEN bearish_candle = 1 THEN 1.0 - (close - low) / candle_size
        ELSE 0.0
    END AS directional_force_percentage
    ,CASE 
        WHEN high <= high_previous AND low >= low_previous THEN 1
        ELSE 0
    END AS inside_candle
    ,CASE 
        WHEN high > high_previous AND low < low_previous THEN 1
        ELSE 0
    END AS outside_candle
    ,CASE
        WHEN bullish_candle = 1 AND bullish_candle_previous = 0 AND close >= high_previous THEN 1
        WHEN bearish_candle = 1 AND bearish_candle_previous = 0 AND close <= low_previous THEN 1
        ELSE 0
    END AS reverse_candle
    ,CASE
        WHEN bullish_candle = 1 AND bullish_candle_previous = 1 AND low >= low_previous THEN 1
        WHEN bearish_candle = 1 AND bearish_candle_previous = 1 AND high <= high_previous THEN 1
        ELSE 0
    END AS trend_candle
    
FROM tab_bronze


