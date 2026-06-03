cd data
python get_mt5_bronze.py -b Ger40 -f 5min -s 2026-01-01 -p 2026-06-01
python transform_silver.py -n trans_silver -b Ger40 -f 5min -s 2026-01-01 -p 2026-06-01
 
cd ../src/feature_store
python create_fs.py -v fs_balance_candles -b Ger40 -f 5min -s 2026-01-01 -p 2026-06-01
python create_fs.py -v fs_current_candle -b Ger40 -f 5min -s 2026-01-01 -p 2026-06-01