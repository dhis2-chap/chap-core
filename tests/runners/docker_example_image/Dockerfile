#FROM ubuntu:22.04
FROM rstudio/r-base:4.6-jammy@sha256:bbb1e4a8a0cd944811ff75514f4035956b0e7150914c95a779d711797a35a446
RUN useradd -ms /bin/bash apprunner
RUN echo "apprunner:apprunner" | chpasswd
USER apprunner
