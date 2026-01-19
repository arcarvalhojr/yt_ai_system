# %%
from googleapiclient.discovery import build
from pathlib import Path
from datetime import datetime, timezone
import polars as pl
import os
from dotenv import load_dotenv

# %%
# load yt api key
load_dotenv()
api_key = os.getenv("YOUTUBE_API_KEY")

# define important paths
base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "data"

# set some configs
min_views = 1500 # for get video from channels that are starting too
max_resu_per_channel = 30
max_days_old = 365 # for filter out old videos 
max_comments_per_vid = 10
api_name = "youtube"
api_version = "v3"

# %%
# function for read the list of yt channels    
def load_channels_list(channels_path):
    with open(channels_path, "r") as f:
        return [line.strip() for line in f if line.strip()]

# function for select videos  
def get_channel_video_id(youtube, channel_id, max_results):
    response = youtube.search().list(
        part="id",
        channelId=channel_id,
        maxResults=max_results,
        order="date",
        type="video"
    ).execute()

    return [item["id"]["videoId"] for item in response["items"]]

# function for get video details and statistics
def get_video_details(youtube, video_ids):
    response = youtube.videos().list(
        part="snippet, statistics",
        id=",".join(video_ids)
    ).execute()

    videos = []
    for item in response["items"]:
        videos.append({
            "video_id": item["id"],
            "title": item["snippet"]["title"],
            "description": item["snippet"]["description"],
            "publishedAt": item["snippet"]["publishedAt"],
            "viewCount": int(item["statistics"].get("viewCount", 0)),
            "likeCount": int(item["statistics"].get("likeCount", 0)),
            "commentCount": int(item["statistics"].get("commentCount", 0)),
        })

    return videos

# function for get relevant video comments
def get_video_comments(youtube, video_id, max_comments):
    response = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=max_comments,
        order="relevance",
        textFormat="plainText"
    ).execute()

    comments = []
    for item in response.get("items", []):
        snippet = item["snippet"]["topLevelComment"]["snippet"]
        comments.append({
            "video_id": video_id,
            "comment": snippet["textDisplay"],
            "likeCount": snippet.get("likeCount", 0)
        })

    return comments

# %%
# run requests
if __name__ == '__main__':
    # open and read the list with the reference channels
    channels_list = load_channels_list(base_dir / "channels_list.txt")

    # send a request via google api python client
    youtube = build(api_name, api_version, developerKey=api_key)
    
    # define today datetime for the filter
    now = datetime.now(timezone.utc)

    videos_data = []
    comments_data = []
    
    for channel_id in channels_list:
        video_ids = get_channel_video_id(
            youtube,
            channel_id,
            max_resu_per_channel
        )

        videos = get_video_details(youtube, video_ids)

        for v in videos:
            published_date = datetime.fromisoformat(
                v["publishedAt"].replace("Z", "+00:00")
            )
            # get videos age
            days_old = (now - published_date).days

            # filter videos
            if v["viewCount"] >= min_views and days_old <= max_days_old:
                v["channel_id"] = channel_id
                videos_data.append(v)

                comments_data.extend(
                    get_video_comments(
                        youtube,
                        v["video_id"],
                        max_comments_per_vid
                    )
                )

    # pollars dataframe
    videos_df = pl.DataFrame(videos_data)
    comments_df = pl.DataFrame(comments_data)

    # save data into parquet files
    videos_df.write_parquet(data_path / "videos_data.parquet")
    comments_df.write_parquet(data_path / "comments_data.parquet")
