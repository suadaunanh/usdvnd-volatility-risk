########################################################
# 0. CÀI & GỌI THƯ VIỆN
########################################################

# install.packages("forecast")
# install.packages("tseries")
# install.packages("ggplot2")

library(forecast)
library(tseries)
library(ggplot2)

########################################################
# 1. ĐỌC & LÀM SẠCH DỮ LIỆU
########################################################

setwd("D:/LUANVAN")  
 tygia_usdvnd <- read.csv("usd_vnd.csv", stringsAsFactors = FALSE)

# Chuyển cột 'ngay' sang Date (định dạng dd/mm/yyyy)
tygia_usdvnd$ngay <- as.Date(tygia_usdvnd$ngay, format = "%d/%m/%Y")

# Chuyển 'lancuoi' từ "25,480.00" -> 25480.00 (numeric)
tygia_usdvnd$lancuoi <- as.character(tygia_usdvnd$lancuoi)
tygia_usdvnd$lancuoi <- gsub(",", "", tygia_usdvnd$lancuoi)
tygia_usdvnd$lancuoi <- as.numeric(tygia_usdvnd$lancuoi)

# Sắp xếp theo ngày (phòng trường hợp dữ liệu bị lộn thứ tự)
tygia_usdvnd <- tygia_usdvnd[order(tygia_usdvnd$ngay), ]

str(tygia_usdvnd)
summary(tygia_usdvnd$lancuoi)

########################################################
# 2. TẠO CHUỖI THỜI GIAN THEO NGÀY
########################################################

tygia_ts <- ts(tygia_usdvnd$lancuoi,
               start     = 1,
               frequency = 1)

summary(tygia_ts)

########################################################
# 3. VẼ DIỄN BIẾN TỶ GIÁ + LOESS
########################################################

ggplot(tygia_usdvnd, aes(x = ngay, y = lancuoi)) +
  geom_line(aes(color = "Ty gia theo ngay"), linewidth = 0.7) +
  geom_smooth(aes(color = "Xu huong LOESS"),
              method = "loess",
              se = FALSE,
              linetype = "dashed",
              linewidth = 1.1) +
  labs(
    title = "Dien bien ty gia USD/VND theo gia dong cua",
    x     = "Thoi gian",
    y     = "Ty gia (VND/USD)"
  ) +
  scale_color_manual(
    values = c(
      "Ty gia theo ngay" = "#0072B2",
      "Xu huong LOESS"   = "#E69F00"
    )
  ) +
  scale_x_date(date_breaks = "1 month",
               date_labels = "%d-%m-%Y",
               expand = c(0.01, 0.01)) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title   = element_text(hjust = 0.5, face = "bold", size = 18),
    axis.title   = element_text(face = "bold"),
    axis.text.x  = element_text(angle = 45, hjust = 1),
    legend.position = c(0.02, 0.98),
    legend.justification = c("left", "top"),
    legend.title = element_blank()
  )


ggplot(tygia_usdvnd, aes(x = lancuoi)) +
  geom_histogram(
    bins = 35,
    fill = "#0072B2",
    color = "white",
    alpha = 0.85
  ) +
  labs(
    title = "Phân bố tỷ giá USD/VND theo giá đóng cửa",
    x = "Tỷ giá (VND/USD)",
    y = "Tần suất"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 18),
    axis.title = element_text(face = "bold")
  )

########################################################
# 4. KIỂM ĐỊNH TÍNH DỪNG (ADF, KPSS)
########################################################

# ADF cho chuỗi gốc
adf.test(tygia_usdvnd$lancuoi)

# Sai phân bậc 1
d1 <- diff(tygia_usdvnd$lancuoi)

# ADF cho chuỗi sai phân bậc 1
adf.test(d1)

# KPSS cho chuỗi gốc
kpss.test(tygia_usdvnd$lancuoi)

# KPSS cho chuỗi sai phân bậc 1
kpss.test(d1)

########################################################
# 5. ACF & PACF CHUỖI GỐC VÀ SAI PHÂN
########################################################

# Chuỗi gốc
plot(tygia_ts,
     main = "Chuỗi tỷ giá USD/VND theo giá đóng cửa",
     xlab = "Thời gian (ngày quan sát)",
     ylab = "Tỷ giá (VND/USD)")
acf(tygia_ts,
    main = "Hàm tự tương quan (ACF) của chuỗi tỷ giá gốc")
pacf(tygia_ts,
     main = "Hàm tự tương quan riêng phần (PACF) của chuỗi tỷ giá gốc")

# Chuỗi sai phân bậc 1
plot(d1,
     type = "l",
     main = "Chuỗi sai phân bậc 1 của tỷ giá USD/VND",
     xlab = "Thời gian (ngày quan sát)",
     ylab = "Sai phân bậc 1")
acf(d1,  main = "ACF của chuỗi sai phân bậc 1")
pacf(d1, main = "PACF của chuỗi sai phân bậc 1")

########################################################
# 6. XÂY DỰNG CÁC MÔ HÌNH ARIMA ỨNG VIÊN
########################################################

fit_110 <- Arima(tygia_ts, order = c(1,1,0))
fit_111 <- Arima(tygia_ts, order = c(1,1,1))
fit_210 <- Arima(tygia_ts, order = c(2,1,0))
fit_211 <- Arima(tygia_ts, order = c(2,1,1))
fit_310 <- Arima(tygia_ts, order = c(3,1,0))

summary(fit_110)
summary(fit_111)
summary(fit_210)
summary(fit_211)
summary(fit_310)

checkresiduals(fit_110)
checkresiduals(fit_111)
checkresiduals(fit_210)
checkresiduals(fit_211)
checkresiduals(fit_310)

# Giả sử lựa chọn ARIMA(1,1,0) là mô hình tốt nhất:
fit_best_full <- fit_110

########################################################
# 7. DỰ BÁO 12 NGÀY TỚI BẰNG ARIMA(1,1,0)
########################################################

h_12 <- 12
fc_110 <- forecast(fit_best_full, h = h_12)
fc_110

# Ngày cuối cùng trong dữ liệu
last_date <- max(tygia_usdvnd$ngay, na.rm = TRUE)

# Tạo vector ngày tương lai
date_future <- seq(from = last_date + 1,
                   by   = "day",
                   length.out = h_12)

# Dữ liệu lịch sử
df_hist <- data.frame(
  ngay  = tygia_usdvnd$ngay,
  tygia = tygia_usdvnd$lancuoi
)

# Dữ liệu dự báo
df_fc <- data.frame(
  ngay = date_future,
  mean = as.numeric(fc_110$mean),
  lo80 = as.numeric(fc_110$lower[,"80%"]),
  hi80 = as.numeric(fc_110$upper[,"80%"]),
  lo95 = as.numeric(fc_110$lower[,"95%"]),
  hi95 = as.numeric(fc_110$upper[,"95%"])
)

# Vẽ
ggplot() +
  geom_line(data = df_hist,
            aes(x = ngay, y = tygia),
            linewidth = 0.7) +
  geom_ribbon(data = df_fc,
              aes(x = ngay, ymin = lo95, ymax = hi95),
              alpha = 0.15) +
  geom_ribbon(data = df_fc,
              aes(x = ngay, ymin = lo80, ymax = hi80),
              alpha = 0.4) +
  geom_line(data = df_fc,
            aes(x = ngay, y = mean),
            linewidth = 0.7) +
  labs(
    title = "Dự báo tỷ giá USD/VND trong 12 ngày tiếp theo – ARIMA(1,1,0)",
    x     = "Thời gian",
    y     = "Tỷ giá (VND/USD)"
  ) +
  scale_x_date(date_breaks = "1 month",
               date_labels = "%m-%Y",
               expand = c(0.01, 0.01)) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title  = element_text(hjust = 0.5, face = "bold", size = 16),
    axis.title  = element_text(face = "bold"),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )

########################################################
# 8. CHIA TRAIN/TEST: 7 NGÀY CUỐI
########################################################

n <- length(tygia_ts)
h_7 <- 7

train_ts <- ts(tygia_ts[1:(n - h_7)],
               start     = 1,
               frequency = 1)

test_ts <- ts(tygia_ts[(n - h_7 + 1):n],
              start     = n - h_7 + 1,
              frequency = 1)

length(train_ts)
length(test_ts)

########################################################
# 9. ƯỚC LƯỢNG CÁC MÔ HÌNH TRÊN TẬP TRAIN
########################################################

# 9.1 ARIMA tự động
model_train <- auto.arima(train_ts,
                          ic    = "aic",
                          trace = TRUE)
model_train

# 9.2 Naive
fit_naive <- naive(train_ts, h = h_7)

# 9.3 Holt (xu hướng tuyến tính)
fit_holt  <- holt(train_ts, h = h_7)

########################################################
# 10. DỰ BÁO 7 NGÀY TỚI VỚI 3 MÔ HÌNH
########################################################
h_12 <- 12
fc_110 <- forecast(fit_best_full, h = h_12)
fc_110

fc_7_arima <- forecast(model_train,
                       h     = h_7,
                       level = 95)

fc_7_naive <- fit_naive$mean
fc_7_holt  <- fit_holt$mean

compare_7 <- data.frame(
  Ngay          = tail(tygia_usdvnd$ngay, 7),
  Thuc_te       = as.numeric(test_ts),
  Du_bao_ARIMA  = as.numeric(fc_7_arima$mean),
  Du_bao_Naive  = as.numeric(fc_7_naive),
  Du_bao_Holt   = as.numeric(fc_7_holt)
)

compare_7

########################################################
# 11. TÍNH RMSE, MAE, MAPE CHO 3 MÔ HÌNH
########################################################

rmse <- function(e) sqrt(mean(e^2, na.rm = TRUE))
mae  <- function(e) mean(abs(e), na.rm = TRUE)
mape <- function(obs, pred) mean(abs((obs - pred)/obs),
                                 na.rm = TRUE) * 100

err_arima <- test_ts - fc_7_arima$mean
err_naive <- test_ts - fc_7_naive
err_holt  <- test_ts - fc_7_holt

results_7 <- data.frame(
  Model = c("ARIMA (auto.arima)", "Naive", "Holt"),
  RMSE  = c(rmse(err_arima),
            rmse(err_naive),
            rmse(err_holt)),
  MAE   = c(mae(err_arima),
            mae(err_naive),
            mae(err_holt)),
  MAPE  = c(mape(test_ts, fc_7_arima$mean),
            mape(test_ts, fc_7_naive),
            mape(test_ts, fc_7_holt))
)

results_7

########################################################
# 12. VẼ BIỂU ĐỒ SO SÁNH 7 NGÀY DỰ BÁO & THỰC TẾ
########################################################

plot(test_ts,
     type = "l",
     lwd  = 2,
     main = "So sánh 7 ngày dự báo và thực tế\nTỷ giá USD/VND",
     xlab = "Ngày (chỉ số quan sát)",
     ylab = "Tỷ giá USD/VND")

lines(fc_7_arima$mean, col = "red",   lwd = 2)
lines(fc_7_naive,      col = "blue",  lwd = 2, lty = 2)
lines(fc_7_holt,       col = "green", lwd = 2, lty = 3)

legend("topleft",
       legend = c("Thực tế", "ARIMA", "Naive", "Holt"),
       col    = c("black", "red", "blue", "green"),
       lwd    = 2,
       lty    = c(1, 1, 2, 3),
       bty    = "n")

