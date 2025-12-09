#include <QApplication>
#include <QFileDialog>
#include <QStringList>
#include <QDebug>
#include "opencv2/core/core.hpp"
#include "opencv2/features2d/features2d.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/calib3d/calib3d.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include <iostream>
#include <vector>

std::shared_ptr<cv::Mat> loadImage(const std::string &filename) {
    auto *image = new cv::Mat(cv::imread(filename));
    if (image->empty()) {
        delete image;
        return nullptr;
    }
    return std::shared_ptr<cv::Mat>(image);
}


std::shared_ptr<cv::Mat> processPair(const std::shared_ptr<cv::Mat> &img1, const std::shared_ptr<cv::Mat> &img2) {
    const cv::Ptr<cv::BRISK> detector = cv::BRISK::create();
    std::vector<cv::KeyPoint> keypoints1, keypoints2;
    cv::Mat descriptor1, descriptor2;

    detector->detect(*img1, keypoints1);
    detector->detect(*img2, keypoints2);
    detector->compute(*img1, keypoints1, descriptor1);
    detector->compute(*img2, keypoints2, descriptor2);
    cv::Mat keypoints1draw, keypoints2draw;
    drawKeypoints(*img1, keypoints1, keypoints1draw);
    drawKeypoints(*img2, keypoints2, keypoints2draw);

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch> > matches;
    matcher.knnMatch(descriptor1, descriptor2, matches, 2);
    std::vector<cv::KeyPoint> matched1, matched2;
    std::vector<cv::DMatch> good_matches;
    float match_ratio = 0.5f;
    for (size_t i = 0; i < matches.size(); i++) {
        cv::DMatch first = matches[i][0];
        float dist1 = matches[i][0].distance;
        float dist2 = matches[i][1].distance;
        if (dist1 < match_ratio * dist2) {
            int new_i = static_cast<int>(matched1.size());
            matched1.push_back(keypoints1[first.queryIdx]);
            matched2.push_back(keypoints2[first.trainIdx]);
            good_matches.push_back(cv::DMatch(new_i, new_i, 0));
        }
    }

    cv::Mat dMatches;
    drawMatches(*img1, matched1, *img2, matched2, good_matches,
                dMatches);
    imshow("Matches", dMatches);

    std::vector<cv::Point2f> points1, points2;
    for (size_t i = 0; i < matched1.size(); i++) {
        points1.push_back(matched1[i].pt);
        points2.push_back(matched2[i].pt);
    }

    
    cv::Mat H;
    std::vector<uchar> inliers;
    double ransacReprojThreshold = 3.0; 
    int maxIters = 2000; 
    double confidence = 0.995; 

    
    H = cv::findHomography(points2, points1,
                           cv::RANSAC,
                           ransacReprojThreshold,
                           inliers,
                           maxIters,
                           confidence);

    
    int inliers_count = 0;
    for (size_t i = 0; i < inliers.size(); i++) {
        if (inliers[i]) inliers_count++;
    }
    std::cout << "Найдено соответствий: " << matched1.size() << std::endl;
    std::cout << "Инлайеров (не-выбросов): " << inliers_count << std::endl;

    
    std::vector<cv::DMatch> inlier_matches;
    std::vector<cv::KeyPoint> inlier_keypoints1, inlier_keypoints2;
    for (size_t i = 0; i < inliers.size(); i++) {
        if (inliers[i]) {
            int new_i = static_cast<int>(inlier_keypoints1.size());
            inlier_keypoints1.push_back(matched1[i]);
            inlier_keypoints2.push_back(matched2[i]);
            inlier_matches.push_back(cv::DMatch(new_i, new_i, 0));
        }
    }

    cv::Mat inlierMatchesImg;
    drawMatches(*img1, inlier_keypoints1, *img2, inlier_keypoints2,
                inlier_matches, inlierMatchesImg);
    imshow("Inlier Matches", inlierMatchesImg);

    
    if (!H.empty()) {
        
        cv::Mat H_float;
        H.convertTo(H_float, CV_32F);
        
        std::vector<cv::Point2f> corners2(4);
        corners2[0] = cv::Point2f(0, 0);
        corners2[1] = cv::Point2f(img2->cols, 0);
        corners2[2] = cv::Point2f(img2->cols, img2->rows);
        corners2[3] = cv::Point2f(0, img2->rows);
        std::vector<cv::Point2f> corners2_transformed(4);
        cv::perspectiveTransform(corners2, corners2_transformed, H_float);
        
        float min_x = std::min(0.0f,
                               std::min(corners2_transformed[0].x,
                                        std::min(corners2_transformed[3].x,
                                                 std::min(corners2_transformed[1].x,
                                                          corners2_transformed[2].x))));
        float max_x = std::max(static_cast<float>(img1->cols),
                               std::max(corners2_transformed[0].x,
                                        std::max(corners2_transformed[3].x,
                                                 std::max(corners2_transformed[1].x,
                                                          corners2_transformed[2].x))));
        float min_y = std::min(0.0f,
                               std::min(corners2_transformed[0].y,
                                        std::min(corners2_transformed[1].y,
                                                 std::min(corners2_transformed[2].y,
                                                          corners2_transformed[3].y))));
        float max_y = std::max(static_cast<float>(img1->rows),
                               std::max(corners2_transformed[0].y,
                                        std::max(corners2_transformed[1].y,
                                                 std::max(corners2_transformed[2].y,
                                                          corners2_transformed[3].y))));
        
        cv::Mat T = cv::Mat::eye(3, 3, CV_32F);
        if (min_x < 0) {
            T.at<float>(0, 2) = -min_x;
            max_x -= min_x;
        }
        if (min_y < 0) {
            T.at<float>(1, 2) = -min_y;
            max_y -= min_y;
        }
        
        cv::Mat H_final = T * H_float;
        
        cv::Mat panorama;
        cv::warpPerspective(*img2, panorama, H_final,
                            cv::Size(static_cast<int>(max_x),
                                     static_cast<int>(max_y)));
        
        if (T.at<float>(0, 2) >= 0 && T.at<float>(1, 2) >= 0 &&
            T.at<float>(0, 2) + img1->cols <= panorama.cols &&
            T.at<float>(1, 2) + img1->rows <= panorama.rows) {
            cv::Mat roi(panorama,
                        cv::Rect(static_cast<int>(T.at<float>(0, 2)),
                                 static_cast<int>(T.at<float>(1, 2)),
                                 img1->cols, img1->rows));
            img1->copyTo(roi);
        } else {
            std::cout << "Внимание: первое изображение выходит за границы панорамы!" << std::endl;
            
            cv::Mat warped_img1;
            cv::warpPerspective(*img1, warped_img1, T, panorama.size());
            
            cv::Mat mask1 = cv::Mat::zeros(panorama.size(), CV_8U);
            cv::rectangle(mask1,
                          cv::Rect(static_cast<int>(T.at<float>(0, 2)),
                                   static_cast<int>(T.at<float>(1, 2)),
                                   img1->cols, img1->rows),
                          cv::Scalar(255), -1);
            warped_img1.copyTo(panorama, mask1);
        }
        
        imshow("Panorama", panorama);
        
        cv::imwrite("panorama_result.jpg", panorama);
        std::cout << "\nМатрица гомографии:" << std::endl;
        std::cout << H << std::endl;
    } else {
        std::cout << "Не удалось найти матрицу гомографии!" << std::endl;
    }

    return img2;
}

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);

    QStringList fileNames = QFileDialog::getOpenFileNames(
        nullptr,
        "Выберите файлы",
        "",
        "Все файлы (*.*);;"
        "Текстовые файлы (*.txt);;"
        "Изображения (*.png *.jpg *.bmp);;"
        "Документы (*.pdf *.doc *.docx)"
    );

    if (!fileNames.isEmpty()) {
        qDebug() << "Выбрано файлов:" << fileNames.size();
        std::shared_ptr<cv::Mat> first = nullptr;
        std::shared_ptr<cv::Mat> second = nullptr;
        for (const QString &fileName: fileNames) {
            qDebug() << "Файл:" << fileName;
            std::string fileNameStr = fileName.toStdString();
            second = loadImage(fileNameStr);
            if (first != nullptr && second != nullptr) {
                first = processPair(first, second);
            } else {
                first = second;
            }
        }
    } else {
        qDebug() << "Файлы не выбраны";
    }

    cv::waitKey();

    return 0;
}
