import cv2
import numpy as np

def blend_images(img1, warped_img2, x_offset, y_offset):
    h1, w1 = img1.shape[:2]
    h2, w2 = warped_img2.shape[:2]
    
    canvas = warped_img2.copy()
    
    mask1 = np.zeros((h2, w2), dtype=np.uint8)
    mask1[y_offset:y_offset+h1, x_offset:x_offset+w1] = 255
    
    gray2 = cv2.cvtColor(warped_img2, cv2.COLOR_BGR2GRAY)
    _, mask2 = cv2.threshold(gray2, 1, 255, cv2.THRESH_BINARY)
    
    overlap = cv2.bitwise_and(mask1, mask2)
    
    overlap_crop = overlap[y_offset:y_offset+h1, x_offset:x_offset+w1]
    
    canvas[y_offset:y_offset+h1, x_offset:x_offset+w1] = np.where(
        overlap_crop[:, :, np.newaxis] == 0, 
        img1, 
        canvas[y_offset:y_offset+h1, x_offset:x_offset+w1]
    )
    
    blended_overlap = cv2.addWeighted(
        img1, 0.5, 
        warped_img2[y_offset:y_offset+h1, x_offset:x_offset+w1], 0.5, 0
    )
    
    canvas[y_offset:y_offset+h1, x_offset:x_offset+w1] = np.where(
        overlap_crop[:, :, np.newaxis] > 0, 
        blended_overlap, 
        canvas[y_offset:y_offset+h1, x_offset:x_offset+w1]
    )

    return canvas

def stitch_two_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des2, des1, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    if len(good_matches) < 10:
        print("매칭점이 충분하지 않습니다.")
        return None

    src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    pts2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    pts2_ = cv2.perspectiveTransform(pts2, H)

    pts1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    pts = np.concatenate((pts1, pts2_), axis=0)

    [xmin, ymin] = np.int32(pts.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(pts.max(axis=0).ravel() + 0.5)

    t = [-xmin, -ymin]
    Ht = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]])

    warped_img2 = cv2.warpPerspective(img2, Ht.dot(H), (xmax - xmin, ymax - ymin))

    result = blend_images(img1, warped_img2, t[0], t[1])

    return result

def main():
    image_paths = ['image/image1.jpg', 'image/image2.jpg', 'image/image3.jpg'] 
    
    if len(image_paths) < 3:
        print("최소 3장 이상의 이미지가 필요합니다.")
        return

    print(f"총 {len(image_paths)}장의 이미지를 리스트에서 확인했습니다.")

    base_img = cv2.imread(image_paths[0])
    
    if base_img is None:
        print(f"이미지를 불러올 수 없습니다: {image_paths[0]}")
        return

    for i in range(1, len(image_paths)):
        print(f"[{i}/{len(image_paths)-1}] 스티칭 중: {image_paths[i]}")
        next_img = cv2.imread(image_paths[i])
        
        if next_img is None:
            print(f"이미지를 불러올 수 없습니다: {image_paths[i]}")
            break
            
        base_img = stitch_two_images(base_img, next_img)
        
        if base_img is None:
            print("스티칭 실패. 오버랩이 부족하거나 이미지가 맞지 않습니다.")
            break

    if base_img is not None:
        cv2.imwrite('stitched_result.jpg', base_img)
        print("성공! 'stitched_result.jpg'로 저장되었습니다.")
        
        h, w = base_img.shape[:2]
        display_img = cv2.resize(base_img, (int(w*800/h), 800)) if h > 800 else base_img
        cv2.imshow('Result', display_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()